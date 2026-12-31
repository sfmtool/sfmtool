# The document model: a loaded reconstruction as a value

A reconstruction loaded into the viewer can be changed: a point deleted, an
image dropped, and in time a pose moved or a track edited. What the viewer holds
for each loaded file is therefore not one reconstruction but a **sequence of
them** -- the one that was read off disk, and one for every change made since --
with a cursor saying which of them is on screen. An edit adds the next one and
moves the cursor forward; undo moves it back. Nothing is ever modified in place,
so undo does not have to reverse anything: it points at a value that is still
there.

That would be unaffordable if each version were a whole copy. A reconstruction
the viewer targets is up to a million points, ten million observations, and
per-point patch bitmaps that are most of its memory, and a run of small edits
must not cost a copy of that per edit. So a version is a **base plus its edits**:
an immutable reconstruction behind a shared pointer, plus the handful of point
changes made on top of it. A point edit shares the base with the version before
it and costs the size of the edit; a bulk edit -- one that changes the image
set or the structure wholesale -- produces a new base, sharing the two heavy
columns with the old one when it did not touch them.

A version has three halves: that value; the node's **bench** as it stood beside
it -- the things being worked on but not yet written into the reconstruction
([bench.md](bench.md)); and the **display transform** the node was drawn under
([scene-graph.md](scene-graph.md) § "The transform"). A document edit produces
the next version with the same bench and transform, a bench step with the same
value and transform, and a **reframe** with the same value and bench. A run of an
op that found nothing to change makes a version with the same three halves, so that
every run is taken back by one undo; where the value had pending edits, the run gives
it with them merged, which is a next value ([../ops.md](../ops.md) § "The surfaces").
The commit
of a bench track states the value and the bench, and the bake of a transform
states all three ([edits/bake-transform.md](edits/bake-transform.md)). One
cursor therefore walks all three, and the person never has to know which of
their steps touched the file.

This spec describes what a node holds, the two kinds of edit, and how the
renderer notices a change. The cursor's own semantics -- undo, redo, truncation,
and how a selection follows an edit -- are in
[edit-history.md](edit-history.md); the bench half is [bench.md](bench.md); the
value type under all of it is
[`../core/reconstruction/edited-reconstruction.md`](../core/reconstruction/edited-reconstruction.md).

## What a node holds

The node is [`SceneNode`](../../crates/sfm-explorer/src/scene.rs)
([scene-graph.md](scene-graph.md)). Its identity -- the `ReconId`, the label, the
path, the eyes, the tint -- belongs to the node and survives every edit; what
changes is the value it shows and the transform it is drawn under. Both live in
a `History`, in [document.rs](../../crates/sfm-explorer/src/document.rs).

```rust
pub struct History { /* versions, cursor, maps, the version on disk */ }

pub struct Version {
    pub serial: VersionSerial,
    pub label: String,
    pub at: jiff::Timestamp,
    /// `None` once the budget has released it.
    pub value: Option<EditedReconstruction>,
    /// The bench beside the value, kept whether or not the value is.
    pub bench: Arc<Bench>,
    /// The display transform in force when the version was made: view state
    /// the timeline remembers, never written, never hashed, and no part of
    /// what `is_dirty` compares. Kept whether or not the value is.
    pub transform: Se3Transform,
    /// The version whose document half this one shares, which is itself for a
    /// version that changed it.
    pub document_serial: VersionSerial,
    /// What the op run that made this version reported, or `None` for a version
    /// no op run made.
    pub op_run: Option<OpRun>,
    pub unshared_bytes: u64,
}

impl History {
    pub fn new(base: SfmrReconstruction, label: impl Into<String>) -> Self;
    pub fn current(&self) -> &EditedReconstruction;
    pub fn current_bench(&self) -> &Arc<Bench>;
    /// The display transform the node is drawn under: the one on the version
    /// at the cursor.
    pub fn transform(&self) -> &Se3Transform;
    pub fn current_version(&self) -> &Version;
    pub fn versions(&self) -> &[Version];
    /// A document edit: the bench and the transform at the cursor are carried
    /// along.
    pub fn push(&mut self, value: EditedReconstruction, map: PointMap,
                label: impl Into<String>) -> VersionSerial;
    /// A bench step ([bench.md](bench.md)).
    pub fn push_bench(&mut self, bench: Arc<Bench>, label: impl Into<String>)
        -> VersionSerial;
    /// A reframe: the transform stated, the value and the bench carried.
    pub fn push_transform(&mut self, transform: Se3Transform,
                          label: impl Into<String>) -> VersionSerial;
    /// The version a finished op run made, with what it reported: the next value
    /// and the map to it, or `None` for a run that left its input unchanged,
    /// which had no pending edits.
    pub fn push_op_run(&mut self, next: Option<(EditedReconstruction, PointMap)>,
                       run: OpRun, label: impl Into<String>) -> VersionSerial;
    /// As many of the three halves as the step changed: `None` carries the one
    /// at the cursor. A commit states two, a bake all three.
    pub fn push_pair(&mut self, value: Option<EditedReconstruction>,
                     bench: Arc<Bench>, transform: Option<Se3Transform>,
                     map: PointMap, label: impl Into<String>,
                     created: Option<CreatedPoints>) -> VersionSerial;
    /// `push_pair` for a step that renumbered measurement or annotation rows:
    /// deleting an image, a measurement or an annotation.
    pub fn push_renumbering(&mut self, value: Option<EditedReconstruction>,
                            bench: Arc<Bench>, transform: Option<Se3Transform>,
                            map: PointMap, rows: StoredRowMaps,
                            label: impl Into<String>,
                            created: Option<CreatedPoints>) -> VersionSerial;
    /// Where a point index of one version is in another, over the point maps.
    pub fn follow(&self, from: VersionSerial, to: VersionSerial, index: u32)
        -> Result<u32, VersionSerial>;
    /// The same walk over the measurement maps, for one kind's rows.
    pub fn follow_measurement(&self, from: VersionSerial, to: VersionSerial,
                              kind: MeasurementKind, index: u32)
        -> Result<u32, VersionSerial>;
    /// And over the annotation maps.
    pub fn follow_annotation(&self, from: VersionSerial, to: VersionSerial,
                             kind: AnnotationKind, index: u32)
        -> Result<u32, VersionSerial>;
    /// Whether the **document** half at the cursor is not the one on disk.
    pub fn is_dirty(&self) -> bool;
    pub fn can_undo(&self) -> bool;
    pub fn can_redo(&self) -> bool;
    pub fn undo(&mut self) -> Option<(VersionSerial, VersionSerial)>;
    pub fn redo(&mut self) -> Option<(VersionSerial, VersionSerial)>;

    pub fn cursor(&self) -> usize;
    pub fn position_of(&self, serial: VersionSerial) -> Option<usize>;
    /// One step towards the version at `target`, as an undo or a redo.
    pub fn step_towards(&mut self, target: usize)
        -> Option<(VersionSerial, VersionSerial)>;

    /// The version the node's file on disk holds: the one it was loaded at,
    /// until a write of the node moves it. The Edit History panel marks it
    /// ([edit-history.md](edit-history.md)).
    pub fn disk_serial(&self) -> VersionSerial;
    pub fn set_disk_serial(&mut self, serial: VersionSerial);
}
```

Node identity is the node's, not the value's: the `ReconId` names the node
across every version, and the tint, the eyes, the solo, the selected
reconstruction and the MCP label addressing all keep working through an edit
without re-pointing.

**The display transform is the third half of a version**, and its rules follow
from the one that put the bench there: a bake that pushed the transformed value
and left the transform to be reset beside it would undo into a frame that is
neither the one before the bake nor the one after.

- **Every push captures the transform in force.** `push_pair` reads it off the
  cursor whenever the step does not state one, so a point deletion records the
  framing it was made under and no caller has to remember to pass it.
- **A reframe states it and nothing else** (`push_transform`): the value half is
  `None`, so the version shares its predecessor's document serial and a clean
  node stays clean; the bench is carried; the map is the empty `Removed`, the
  identity. Its unshared bytes are a bench step's.
- **Undo, redo and a jump restore it** in the step that moves the cursor, since
  `transform()` is read off the version the cursor lands on.
- **It stays out of the dirty marker, the content hash and every save.** A save
  writes the value at the cursor, and the value has never heard of the
  transform, so `is_dirty`, `content_xxh128`, `to_minimal` and the `*` in the
  tree row and the window title behave exactly as they would without it.
- **A version whose value the budget released keeps its transform**, beside its
  label and its map: it is eight floats, and the budget is about values.
- **The node reads it and never writes it.** `SceneNode::transform()` delegates
  to the history, so an assignment that skipped the push cannot be written. Nothing re-reads a node in place, either: `Open` on a
path that is already loaded appends a second node for it, with a history of its
own, so two nodes over one file are two independent documents.

A **version serial** is minted from a process-wide counter and never reused, by
any node, including by a version a discarded redo tail took with it. It is what
the Action Log names a step by, and what a map is keyed on.

**Each step keeps a measurement map beside its point map.** A stored
measurement has no portable id, so its row is its only name, and two edits
renumber rows: deleting an image drops the measurements with an endpoint in it that
no other image sees, and deleting a measurement drops one row. Each pushes its row map as the step's
`MeasurementMap` (`push_renumbering`); every other step's is the identity,
including a measurement commit that appends a row, since no row moves and the
item seated on the new row lives only in the commit's descendants.
`follow_measurement` walks the version graph over these maps as `follow` walks
it over the point maps, which is how a measurement item's origin is followed to
the cursor ([bench.md](bench.md) § "Measurement items").

**A step keeps an annotation map the same way.** A stored annotation is named
by its kind and row too, and two edits renumber its rows: deleting an image
drops the edges left with fewer than two vertices, and deleting an annotation
drops one row. The two maps of a step are one `StoredRowMaps`, each a
`KindRowMap` of its own kind (`MeasurementMap`, `AnnotationMap`), the identity
unless the step pushed one. `follow_annotation` walks the annotation maps,
which is how an annotation item's origin is followed to the cursor, and an
undo or a redo carries the selected annotation through each step's map. The
selected annotation follows the map of its own kind: the measurement map while it
is a measurement and the annotation map while it is an edge
([bench.md](bench.md) § "Annotation items",
[scene-graph.md](scene-graph.md) § "Tree rows").

The node offers the reads every panel makes:

```rust
impl SceneNode {
    /// The value: base plus this version's point edits.
    pub fn edited(&self) -> &EditedReconstruction;
    /// The base of that value.
    pub fn recon(&self) -> &SfmrReconstruction;

    pub fn point_count(&self) -> usize;
    pub fn image_count(&self) -> usize;
    pub fn infinity_point_count(&self) -> usize;
    pub fn is_point_deleted(&self, index: u32) -> bool;
}
```

`recon` is the read path for anything addressed by an index the overlay keeps
stable: an image, a camera, one point, one point's track, whether a column is
present. It is a borrow of the base, so a run of point edits hands back the same
reference every time, and that identity is what the upload path keys on.

`point_count`, `image_count` and `infinity_point_count` are the counts the
viewer *shows* -- the Scene panel's row, the viewport's stats overlay, the MCP
scene reply -- and they read the overlay rather than the base, in O(1) or in the
size of the edit. So does the observation count beside them,
`EditedReconstruction::observation_count`: an edit adds and removes whole
tracks, so a count taken off the base would report what the file held when it
was opened and not what this version holds. Nothing on a frame path
materialises: the counts are
subtraction, and every per-frame read is per-point or per-image.

### Why the value is not simply a reconstruction

A node could have held one `SfmrReconstruction` and replaced it per edit. It
does not, for two reasons that pull the same way. The first is cost: a version
per edit is a version per keystroke, and a whole value is a copy of a
million-point cloud. The second is that undo of an in-place change needs an
inverse, and an inverse that disagrees with what the operation did is a class of
bug that cannot be tested away. Storing the previous value has no inverse to
disagree with.

The value model is enforced rather than merely intended: the base is never
written through, `Arc::make_mut` appears nowhere, and there is no interior
mutability in the document. An edit's `&mut` reaches the *overlay* a version
owns, never anything a second version can see.

## Two kinds of edit

Both edits live in
[state/edits.rs](../../crates/sfm-explorer/src/state/edits.rs), as methods on
`AppState`, and both are functions from the value at the cursor to the next
value.

```rust
impl AppState {
    pub fn delete_selected_point(&mut self) -> Result<(), String>;
    pub fn delete_point(&mut self, point: PointRef) -> Result<(), String>;
    pub fn delete_points(&mut self, recon: ReconId, points: &[u32]) -> Result<(), String>;
    pub fn delete_image(&mut self, image: ImageRef) -> Result<(), String>;
    pub fn undo(&mut self, id: ReconId) -> Result<(), String>;
    pub fn redo(&mut self, id: ReconId) -> Result<(), String>;
    pub fn can_undo(&self, id: ReconId) -> bool;
    pub fn can_redo(&self, id: ReconId) -> bool;
}
```

**Delete point is the point edit.** It clones the current value -- which clones
the overlay and shares the base pointer -- calls
`EditedReconstruction::delete_point`, and pushes the result. The base is the same
`Arc`, every other index still means what it meant, and the version's unshared
cost is one `u32`.

**Deleting many points is the same edit, once.** `delete_points` deletes a list
of one reconstruction's points as one version through
`EditedReconstruction::delete_points`, which checks every index before it
deletes any, so a list naming a point that is out of range or already deleted
pushes nothing. The list need not be sorted or unique; the version's map is
`PointMap::Removed` of the sorted list with duplicates dropped, which is the
order the map's lookup needs. `delete_point` is its one-element call, so the two
cannot come to differ in their labels, their maps or how they move the
selection. The label names the point when there is one (`Deleted point 7 in
run_a`) and counts them otherwise (`Deleted 3412 points in run_a`). A version of
`N` deleted points costs `4N` bytes beyond the overlay it shares. MCP reaches it
as `delete_points` ([mcp-server.md](mcp-server.md) § "`delete_point` /
`delete_points` / `delete_camera_image`").

**A point edit that creates is the same shape.** A commit of a bench track reads
the point's whole record, rewrites its track, and calls
`EditedReconstruction::replace_point`, so the point takes a new index while
remaining the same point and the version's map is the pair saying which index
became which; a commit with no point behind it calls
`EditedReconstruction::add_point` and the map names the created index. Its own
spec is [`edits/commit-track.md`](edits/commit-track.md).

**Delete image is the bulk edit.** It materialises the current value when the
overlay is not empty, runs `SfmrReconstruction::subset_by_image_indices` over the
remaining images with orphaned points dropped, and pushes the output as the next
version's base with an empty overlay. The image set is renumbered, so every
image index at or past the deleted one moves down by one, and the points the
deleted image was the only witness of are gone. The bench beside the value is
renumbered in the same version, because its observations name images by the
same indexes: an observation in the deleted image is dropped, an edge's
vertex or a distance's endpoint in it moves to another image or is removed, and an item left
with none is discarded ([bench.md](bench.md) § "One history for the pair").

An edit that cannot run changes nothing and returns the sentence saying why: no
point selected, an empty list of points, a point already deleted, an image
already gone, or the node's last image, which cannot be deleted because a
reconstruction with no images is not one.

### What a bulk edit owes the rest of the viewer

A point edit moves no image index, so nothing keyed by one has to be told; what
it does owe is the section below. A bulk edit renumbers the image set, and a
cached decode or a selected index keyed by an image is then a statement about a
different photo. So `delete_image`, undo and redo each drop the node's SIFT
cache and clear its hover state, and the caller drops the panel-local texture
caches -- the same three-part release closing a node performs. The decoded
photographs are not dropped: the photograph cache is keyed by file path, which
a renumbering does not change
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)). The image and camera **selections**
are not dropped with them: they name a photograph the person is looking at
rather than a cached product, so they are carried across by name and cleared
only where the version arrived at has no such photograph
([edit-history.md](edit-history.md), "What follows a map"). The node keeps
its `ReconId` through all of it, which is what makes an edit different from
closing and re-opening: the tint, the transform, the solo and the MCP addressing
carry over untouched. The bench is not a cache and is not dropped either: it is
half of the version, and `delete_image` renumbers it with the image set, as above;
the focused item's selected observations follow that renumbering.

### What a point edit owes it

What a point edit owes is everything that is a statement *about* the points
rather than keyed by an index: which of them are live, and which point an index
resolves to.

The 3D viewport pays that every frame, through the deleted mask below. A panel
that prepares a list once and keeps it across frames pays it by putting the
version's serial in the key it decides staleness with. The Image Detail panel's
feature overlay is the one that prepares such a list, and the serial is why a
deleted point's features stop being drawn on the next frame; without it the
overlay outlives the edit, and a click lands on an index the version has no
point at.

A panel reading an index *into the base* has to follow it as well.
`PointSet::image_feature_to_point` is built once per base and says nothing about
the versions above it, so the overlay maps every entry through
`EditedReconstruction::live_index_of_base`: the base index itself when no edit
touched the point, the addition that superseded it when one replaced it, and
nothing at all when the version deleted it.

## Change detection by identity

The 3D viewport draws from GPU buffers filled from the node: a point instance
buffer, frustum and image-quad geometry, a thumbnail atlas, and patch instances
with their bitmap atlas. Each node's buffers live in one bundle, and the bundle
remembers **the base its buffers were built from**.

The frame's upload phase, in
[app.rs](../../crates/sfm-explorer/src/app.rs), asks per node:

```rust
if renderer.base_changed(id, &base) {
    renderer.upload_points(device, id, recon);
    renderer.upload_thumbnails(device, queue, id, recon, node.display_thumbnails.as_ref());
    renderer.upload_patches(device, queue, id, recon);
    renderer.set_uploaded_base(id, base);
}
renderer.update_point_mask(queue, id, &node.edited().deleted_points, marks);
```

`base_changed` is a pointer comparison against the stored `Arc`
([upload/overlay.rs](../../crates/sfm-explorer/src/scene_renderer/upload/overlay.rs)).
A load and a bulk edit each hand the node a base the renderer has not seen, and
the three uploads run. A point edit, an undo of one, and a redo of one
all leave the base the same allocation, so none of them does.

**The two atlases are keyed on their own pixels, not on the base.** A new base
is a coarse signal: it says the value changed, not which part of it. The
thumbnail atlas is a function of the node's display thumbnails, the image
set's own thumbnail column and the image list (see
[camera-views.md](camera-views.md) § "Thumbnail loading"), and the patch atlas of the patch bitmap column and the packing over it, and a bulk edit
rewrites poses, positions and patch frames while touching neither column.
Rebuilding an atlas means a texture allocation and one `write_texture` per tile,
which on a node with tens of thousands of patches is the whole cost of the
upload; the instances are a single buffer write. So each upload holds the column
it was built from, by pointer -- materialisation keeps that `Arc` when no edit
touched a patch -- and rebuilds only when the pointer moves, or, for patches,
when the set of points carrying one packs into different slots. `delete_image`
builds both columns afresh and so takes the rebuild path, which is right: its
table is a different table. This is what makes stepping through a node's history
cost the edit rather than the node.

**The scene scale is the view's, not the data's.** `length_scale` is derived
from the union of the loaded nodes on the two occasions that leave the viewer
nothing to keep: a node arriving, whose data nothing has been sized against yet,
and a node transform, which changes the world the scale is measured in. A bulk
edit is neither, though it reaches the upload phase exactly as a load does. The
upload phase tells the two apart by asking whether the node had a base before
this one (`has_uploaded_base`), so an edit leaves the Scene slider, and every
sizing that reads it, where the user put it.

**The deleted set reaches the shaders as a mask.** Each bundle carries, beside
its point instance buffer, a second instance buffer of one `u32` per point: `1`
alive, `0` deleted, and `2` to `4` alive and called out by the viewport
(`marks`, a `PointMarks`: the points a camera being moved observes, and the eraser
brush's painted points and the points under its circle; the words and their
colours are in [point-cloud-rendering.md](point-cloud-rendering.md) § "Per-Point
Data"). `update_point_mask` writes only the entries that the deleted set or a
mark moved, so an edit costs four bytes per point it touched rather than a
rewrite of the node. The point shader emits a clipped vertex for a masked point,
so it draws nothing, occludes nothing and answers no pick. Patches carry the same
mask, one entry per surfel; because the patch instances and the atlas are
compacted over the points that carry a bitmap, the bundle keeps the
point-index-to-slot map the mask write needs.

The changed entries of each buffer are written as runs of consecutive
positions, one `write_buffer` per run, rather than one 4-byte write per entry. A
stroke of the eraser brush can change thousands of entries in a frame, and those
indexes are scattered through the point order, since the order is not spatial,
so many runs are one entry long. Two alternatives were not measured: bridging a
short gap between runs by rewriting the unchanged words in it, and rewriting the
whole buffer once the changes exceed some fraction of it.

**The overlay's additions are a second set of buffers.** A point the overlay adds
has no instance in the base's buffers, and putting one there would mean
rebuilding a million instances for one point. So the additions get their own
point instance buffer and their own liveness buffer, drawn after the base's in
the same pass with the same global uniforms, and their patches get their own
small atlas drawn after the base's. The base's buffers, its atlas and its bind
groups keep their identity across every point edit.

A second, small atlas rather than slots appended to the base's: the base's atlas
is exactly what a run of point edits shares, and appending to a texture means
building a new one. The packing arithmetic is the same code over a shorter list,
and each `PatchResources` already carries its own grid dimensions in its own
uniform block, so two atlases are two draws in one pass and nothing in the shader
tells them apart. The frame's uniform write and the patch pass walk the same
list, `ReconResources::patch_atlases`, because a block also carries the
view-projection: an atlas the write misses reads a zero one and collapses every
surfel it holds to a clipped vertex ([patch-rendering.md](patch-rendering.md)
§ "The overlay's additions get a second atlas"). An addition's surfel instance
carries its **edited** index, so one mask write finds either atlas's slot.

The additions carry their own copy of the node's per-recon uniform block for one
field: their pick base is the node's plus its base instance count, and the node's
pick range covers both. An addition's global pick id is then
`point_pick_base + edited index`, exactly as a base point's is, so the readback
resolves an addition with no special case.

They are rebuilt when the addition set's `(point count, observation count)` moves,
which is a complete signal and O(1): additions are append-only along a node's
history, and that history is linear because a new edit discards the redo tail, so
two versions of one base whose addition sets agree on both counts hold the same
additions. A new base clears them, since their indexes are relative to the base's
point count.

Undoing to a version whose base is the one on the GPU therefore writes the mask
and drops or rebuilds the additions, and nothing else; the GPU cost of an undo is
the size of what it undid. A materialisation replaces both sets of buffers with
one, through the row map.

**What the selection lights up is keyed on the version too.** The frustums of
the images that observe the selected point are coloured from that point's
**track**, and the track is the version's rather than the index's: a
retriangulation of every point renumbers nothing of its own and can leave a
point observed from a different set of images, so a gate that compared the
selection alone
would read no change at all and go on lighting the frustums of the version
before. The selection is therefore compared as the pair `(point, version
serial)` -- `app::selected_point_source` -- which is what the track rays are
already gated on ([architecture.md](architecture.md) § "Track Ray
Visualization"). The selection highlight and the patch highlight need no such
rule: they are per-frame uniform writes rather than buffers held between frames.

**Node transforms are detected the same way.** Mirroring a node's transform onto
its bundle reports whether it differs from the one the bundle held, and that
answer is what re-derives the global `length_scale`, re-sizes frustum geometry
and rebuilds the CPU-space track rays. What was last drawn is what is compared
against, so no counter has to be kept in step with the field it describes.

## The history budget

A node holds at most `HISTORY_BUDGET_BYTES` -- 4 GiB -- of unshared bytes across
the versions whose values it still has. Past that, the oldest values are
released, oldest first, never the version at the cursor. A released version keeps
its place, its label, its serial and its map; it is simply no longer a version
the cursor can reach, and undo refuses at it rather than stepping onto it. A version
that an op's run made also keeps the values of the whole run, and loses the ones
with an entry per point, per image or per camera, whose bytes count toward the budget
([../ops.md](../ops.md) § "The surfaces").

The unshared cost of a version is what it holds that its predecessor did not: the
overlay alone when the two share a base, and otherwise the base's light columns
plus the thumbnail and patch-bitmap arrays only when this base does not point at
the same allocations; plus the bench items its predecessor's bench does not
share, each charged its observations and its patch bitmap
([bench.md](bench.md)). On the largest reconstruction measured -- 1 354 MB in
memory, of which 1 189 MB are those two columns -- that is some 165 MB for a
bulk edit, so the budget holds twenty-odd of them, or any number of point edits.

**Columns the open filled in for display** are counted by where they live. A
node's display thumbnails, which the open builds for a file carrying none, are
held once on the node beside the history and belong to no version, so no version
is charged for them. Patch bitmaps the open renders for such a file are in the
value, marked `PointSet::patch_bitmaps_for_display`, so every reader of the
column sees them as it would a file's own; they are charged like any bitmap
column, and like one are shared by pointer between versions that keep them. The
mark leaves them out of every save and every content hash, so the value keeps
the identity of the file it was read from
([background-tasks.md](background-tasks.md) § "Opening a file").

It is a constant, not a setting: it is a ceiling that keeps a session from
exhausting memory, not a quantity anyone has a reason to tune from the window.

## Implementation notes

**Derived aggregates are as of the last base change.** The auto point size, the
inter-camera distance and the node's bounding sphere are computed over the whole
point cloud during the point upload, which a point edit does not run. So after a
point deletion they describe the base rather than the version: a splat size and a
bounding sphere that include a point no longer drawn. Both are visual scale
hints, both move by less than a point's worth on a deletion, and both are
re-derived at the next bulk edit. An incremental update is not worth an
approximation that has to be kept honest.

**The bulk edit's map is derived by scanning, not restated.**
`subset_by_image_indices` returns the subset and nothing about which points it
dropped, so `delete_image` calls `RowMap::by_scan` on that call's input and
output, with the image map its keep list already describes
([`../core/reconstruction/edited-reconstruction.md`](../core/reconstruction/edited-reconstruction.md),
"The scanned row map"). The scan walks both point lists in order and reads off
what happened between them, so the viewer restates neither the rule for which
points a dropped image orphans nor any other edit's, and the next bulk edit gets
its map for free. The version's map is that row map, chained after the
materialisation's when there was one.

**Per-point reads go through the overlay.** Every read of one point's record --
its geometry, its track, its keypoints, its patch frame and bitmap, its
constraint -- resolves through `EditedReconstruction::point`, so a point the
version modified or added is what the panels show and a point it deleted resolves
to nothing. That covers Track View, the track rays, the pick
path, Go to Point, the Image Detail panel's embedded-features overlay and its
per-point colourings, the track-highlight helpers, and the MCP `get_point` reply.
The embedded-features overlay walks the version's **live indexes** rather than
the base's rows, which is base-minus-deleted followed by the additions.

What still reads the base is what the overlay does not change: the image set,
the cameras, the thumbnails, and **column presence**, which an addition set never
introduces or removes. Nothing on a frame path materialises.

## Testing

`crates/sfm-explorer/src/document/tests.rs` covers the history in isolation: the
cursor, truncation, the maps that outlive a truncation, and the budget releasing
values and never maps. Each `PointMap` case forward and inverse is covered where
the type lives, in `crates/sfmtool-core/src/reconstruction/edited/tests.rs`.

`crates/sfm-explorer/src/state/edits/tests.rs` covers the two edits end to end --
that a point edit leaves the base the same `Arc` and moves the count by one, that
a many-point delete is one version whose map is the sorted unique list and which
one undo reverses, that a bulk edit produces a new base with an empty overlay under the same `ReconId`,
that a refused edit leaves the history alone, and what the Action Log records.

`crates/sfm-explorer/src/display_transform/tests.rs` covers the third half: that
a reframe is a version that leaves the node clean and shares its predecessor's
document serial, that an ordinary edit records the framing in force so two undos
across a reframe and a deletion give the reframed transform and then the
original, that a reframe truncates the redo tail, and that an undo of a bake
restores the value and the transform together.

`crates/sfm-explorer/src/scene_renderer/upload/tests.rs` covers the upload path
against a real `wgpu` device on the `noop` backend: that an unchanged base
uploads nothing, that a point edit uploads nothing and moves only the mask, that
undoing back to the loaded value clears the mask without an upload, and that a
new base re-uploads exactly once.

`crates/sfm-explorer/tests/ui_basic.rs` covers the menu bar in a real window: the
Edit menu opens, and lists every item, each greyed, when nothing is loaded.

## Non-goals

- Editing across nodes in one version. An edit names one node.
- Running a *point* edit off the GUI thread. One costs microseconds, so a thread
  hop and a frame of latency would buy nothing. The bulk edits do run off it,
  under a panel that reports what they are doing
  ([background-tasks.md](background-tasks.md)), and the value
  semantics above are what make that safe.
- Undo of display state -- the eyes, the tint, the solo, the panel layout.
  Those are not versions of the reconstruction. The display transform is the
  one exception, and it is one because a bake crosses it into the value: it is
  on the timeline so that an undo of the bake can put the framing back with the
  data.
- Persisting the history. Saving a node is proposed in
  [`../drafts/sfm-explorer-editing.md`](../drafts/sfm-explorer-editing.md); a
  save writes the value, not the versions.
- Re-reading a node's file. Nothing reloads a node in place: `Open` on a path
  that is already loaded appends a second node for it, with a history of its
  own, and a node's value changes only through that history.
