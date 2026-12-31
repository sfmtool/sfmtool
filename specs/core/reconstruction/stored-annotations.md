# The annotations a reconstruction stores

A reconstruction can hold **annotations**: things a person marked in its
photographs. There are two kinds. A **distance** is a physical length stated
between two endpoints, each a pixel of one image. An **edge** is a polyline
drawn along an edge of the scene, each of its vertices a pixel of one image
with the direction of the edge there and the sides on which there is a surface.
The `.sfmr` file stores them in its
`annotations/` section
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
This spec says how a reconstruction in memory holds them, and what each
operation that changes or rewrites a reconstruction does to them, so that no
operation writes an endpoint or a vertex whose image index no longer names its
image, and none leaves an edge out without saying so.

An endpoint or a vertex names its image by index and states everything else, its
pixel and a vertex's tangent and side flags, in that image's own pixel axes. So
an operation that keeps every image at its index carries the annotations as they
are, whatever it does to poses, cameras and points, and only an operation that
drops images, puts them in another order or writes other images has a rule of
its own.

## Rust API

The types are the format crate's, in
[annotations.rs](../../../crates/sfmtool-sfmr-format/src/annotations.rs) and,
for the distances,
[annotations/distance.rs](../../../crates/sfmtool-sfmr-format/src/annotations/distance.rs),
re-exported from `sfmtool_core`. A reconstruction holds them in its image
set ([image_set.rs](../../../crates/sfmtool-core/src/reconstruction/data/image_set.rs)).

```rust
pub struct AnnotationsData {
    pub distance: Option<DistanceAnnotationsData>,
    pub edge: Option<EdgeAnnotationsData>,
}
impl AnnotationsData {
    pub fn is_empty(&self) -> bool;
    pub fn annotation_distance_count(&self) -> usize;
    pub fn annotation_edge_count(&self) -> usize;
    pub fn edge_vertex_count(&self) -> usize;
    pub fn set_metadata_counts(&self, metadata: &mut SfmrMetadata);
}

/// The distance kind's columns, as the file stores them.
pub struct DistanceAnnotationsData {
    pub distances: Array1<f32>,      // (N,)       NaN where none is stated
    pub units: Array1<u8>,           // (N,)       a `LengthUnit` code
    pub image_indexes: Array2<u32>,  // (N, 2)     0xFFFFFFFF where not placed
    pub endpoints_xy: Array3<f32>,   // (N, 2, 2)  NaN where not placed
    pub labels: Vec<String>,         // N
}
impl DistanceAnnotationsData {
    pub fn len(&self) -> usize;
    pub fn rows(&self) -> Vec<DistanceAnnotationRow>;
    pub fn from_rows(rows: &[DistanceAnnotationRow]) -> Self;
}
pub struct DistanceAnnotationRow {
    pub endpoints: [Option<DistanceEndpoint>; 2],
    pub distance: Option<f32>,
    pub unit: LengthUnit,
    pub label: String,
}
pub struct DistanceEndpoint { pub image: u32, pub xy: [f32; 2] }

/// The edge kind's columns, as the file stores them.
pub struct EdgeAnnotationsData {
    pub vertex_counts: Array1<u32>,           // (N,)   vertices per edge
    pub image_indexes: Array1<u32>,           // (V,)   the image of each vertex
    pub vertices_xy: Array2<f32>,             // (V, 2) its pixel
    pub vertex_tangents_xy: Array2<f32>,      // (V, 2) the edge's unit tangent there
    pub vertex_sides_left_right: Array2<u8>,  // (V, 2) 1 where a surface is on that side
    pub labels: Vec<String>,                  // N
}
impl EdgeAnnotationsData {
    pub fn len(&self) -> usize;          // N
    pub fn vertex_count(&self) -> usize; // V
    pub fn rows(&self) -> Vec<EdgeAnnotationRow>;
    pub fn from_rows(rows: &[EdgeAnnotationRow]) -> Self;
}
pub struct EdgeAnnotationRow { pub vertices: Vec<EdgeVertex>, pub label: String }
pub struct EdgeVertex {
    pub image: u32,
    pub xy: [f32; 2],
    pub tangent_xy: [f32; 2],
    pub surface_left: bool,
    pub surface_right: bool,
}

pub fn validate_annotations(
    annotations: &AnnotationsData, camera_indexes: &[u32], cameras: &[SfmrCamera],
) -> Result<(), String>;

pub struct ImageSet { /* … */ pub annotations: AnnotationsData }
impl ImageSet {            // and the same three on SfmrReconstruction
    pub fn annotation_distance_count(&self) -> usize;
    pub fn annotation_edge_count(&self) -> usize;
    pub fn edge_vertex_count(&self) -> usize;
}
impl SfmrReconstruction { pub fn annotations(&self) -> &AnnotationsData; }
```

The section is one struct with an `Option` per kind, so that a further kind
adds a field and no second layout, one value goes wherever the annotations go,
and the default value is a reconstruction with no annotations. A reader of one
kind takes its field, `annotations.distance`. The columns stay flat arrays
in their on-disk shapes, since that is what the file, the hash and Python
exchange; `rows` and `from_rows` are for code that works row by row.
`rows` does not panic on columns that disagree in length, which only a value
built by hand has: it gives each edge the vertices that are there.

The annotations are in the image set because every rule they are checked by
is about the images: `validate_annotations` takes each image's camera and
the cameras, and refuses what the format refuses. A load checks them
(`SfmrReconstruction::from_sfmr_data`), and a save checks them again in the
writer, so a value changed by hand into something the format refuses is
refused when it is saved, with an error and no file.

## What each operation does to the edges

The distances follow the same table but for what is said after it.

| Operation | The edges |
|-----------|-----------|
| Load and save (`from_sfmr_data`, `to_sfmr_data`, `save`, and so `sfm ws upgrade`) | Carried as they are, with the counts in the metadata set from them |
| `apply_se3_transform`, a point filter, a bundle adjustment, a change of camera model, and any other edit of poses, cameras or points | Carried as they are: none of them moves a pixel of an image |
| `EditedReconstruction::materialize` | The value's: its own where an edit set them (`with_annotations`), and otherwise the base's ([edited-reconstruction.md](edited-reconstruction.md#annotations-of-the-values-own)) |
| `commit_annotation`, `delete_annotation` | One row replaced, appended or removed, the others as they are, in a value that shares its base ([../bench/editable-annotation.md](../bench/editable-annotation.md)) |
| `add_images` | Carried as they are: the existing images keep their indexes |
| `subset_by_image_indices` | Each vertex in a kept image takes its image's new index; a vertex in a dropped image moves to a kept image that sees the same place, and is dropped where there is none; an edge left with fewer than two vertices is dropped whole |
| `sort_images_by_name` | Each vertex takes its image's new index, through the subset; nothing is dropped |
| `merge_edge_annotations`, for a merge of several reconstructions | Each vertex takes its image's index among the merged images; a vertex in an image the merge leaves out is dropped, and an edge left with fewer than two vertices is dropped whole; an edge that an earlier input also holds is left out ([point-correspondence.md](point-correspondence.md#merging-edges-merge_edge_annotations)) |

**The distances.** `commit_measurement` and `delete_measurement`
([../bench/editable-measurement.md](../bench/editable-measurement.md)) change
one of their rows. In an image subset an endpoint in a kept image takes its
image's new index, and one in a dropped image moves to a kept image that sees the
same place. Where one has no such image, the distance is dropped whole, since a
distance with an endpoint lost states nothing about the scene. An endpoint that is
not placed is in no image and drops nothing.
Several reconstructions' distances are merged by `merge_distance_annotations`
([point-correspondence.md](point-correspondence.md#merging-distances-merge_distance_annotations)).

**An image subset.** A kept vertex keeps its pixel, its tangent and its side
flags, which do not depend on its neighbours, and the kept vertices and
edges keep their order. A vertex in a dropped image is looked for in the kept
images by `move_edge_vertices`
([measurement-endpoint.md § "Moving an edge's vertex to another image"](measurement-endpoint.md#moving-an-edges-vertex-to-another-image)):
it takes the pixel, the tangent and the flags that the same place has there. The
search reads the reconstruction as it was before the drop, which still holds the
image and the points that go with it. A vertex with no
position in its image, and one no kept image sees, are dropped. Where a vertex is
dropped from within an edge, the vertices before and after it become neighbours,
joined by a segment nobody drew. An edge left with fewer than two vertices is
dropped whole, with the vertices that had moved. With no edge left, the
reconstruction holds no edges, and with no distance left either, no annotations.

An endpoint of a distance in a dropped image is looked for in the same way, by
`move_measurement_endpoints`
([measurement-endpoint.md § "Moving a distance's endpoint to another image"](measurement-endpoint.md#moving-a-distances-endpoint-to-another-image)).
The two endpoints are looked for each by itself, so both can move, to different
images, and one in a kept image stays at its pixel. The stated length, the unit, the
label and the order of the distances stay as they are. A distance is dropped whole
where an endpoint in a dropped image has no position there or no other image.

`subset_by_image_indices` returns the reconstruction alone.
`subset_by_image_indices_with_report` also returns an `AnnotationSubsetReport`, with
one part for each kind. Of the distances it holds the endpoints moved, the distances
dropped, and the row each one now has, and of the edges the vertices moved, the
vertices the result no longer holds, those of the edges
dropped whole included, the edges dropped whole, and per edge where each vertex
is now. SfM Explorer follows its selection by the rows and the places. The `text` of
each part says its counts in the words `sfm xform` and SfM Explorer both use:
*distances: 2 endpoints moved to other images, 1 of 3 distances dropped*, and *edges:
3 of 4 vertices moved to other images, 1 dropped, 1 of 2 edges dropped*, or *moved to
another image* for one, each part only where its count is not zero. It is a second
function because the first has more than sixty call sites, nearly all of which hold no
annotations or drop no image. A moved vertex of an edge dropped whole counts as
dropped, and an endpoint that could move, of a distance dropped for its other one, is
not counted as moved.
Where nothing is in a dropped image nothing is searched or copied. Where an endpoint
or a vertex is, the reconstruction is copied once for both kinds, since the search
reads a value that owns it.

```rust
pub struct AnnotationSubsetReport {
    pub distances: DistanceSubsetReport,
    pub edges: EdgeSubsetReport,
}
pub struct DistanceSubsetReport {
    pub endpoints_moved: usize,
    pub distances_dropped: usize,
    pub rows: Vec<Option<u32>>, // by row before: the row now, None where dropped
}
impl DistanceSubsetReport {
    pub fn text(&self, before: &SfmrReconstruction) -> Option<String>; // None: nothing to say
}
pub struct EdgeSubsetReport {
    pub vertices_moved: usize,
    pub vertices_dropped: usize,
    pub edges_dropped: usize,
    pub vertex_places: Vec<Option<Vec<Option<usize>>>>,
}
impl EdgeSubsetReport {
    pub fn edge_rows(&self) -> Vec<Option<u32>>;
    pub fn text(&self, before: &SfmrReconstruction) -> Option<String>; // None: nothing to say
}
impl SfmrReconstruction {
    pub fn subset_by_image_indices_with_report(
        &self, image_indices: &[u32], drop_orphaned_points: bool,
    ) -> Result<(Self, AnnotationSubsetReport), String>;
}
```

## Python bindings

The section crosses to Python as a dict with one key per kind present,
`{"distance": {...}, "edge": {...}}`, or `None` when there are no annotations.
The distance dict holds the five columns under the file's names: `distances`
(`(N,)` `float32`), `units` (`(N,)` `uint8` codes indexing
`sfmtool.fileio.LENGTH_UNIT_NAMES`), `image_indexes` (`(N, 2)` `uint32`),
`endpoints_xy` (`(N, 2, 2)` `float32`) and `labels` (`list[str]`). The edge dict
holds the six columns under the file's names: `vertex_counts` (`(N,)`
`uint32`), `image_indexes` (`(V,)` `uint32`), `vertices_xy` and
`vertex_tangents_xy` (`(V, 2)` `float32`), `vertex_sides_left_right`
(`(V, 2)` `uint8`) and `labels` (`list[str]`). A dict naming no kind, an
unknown kind or an unknown column raises `ValueError`, a missing column
`KeyError`, and a column of another dtype or rank `TypeError`
([annotations.rs](../../../crates/sfmtool-py/src/annotations.rs)).

- `sfmtool.fileio.read_sfmr` returns it under the key `"annotations"`, and
  `write_sfmr` and `SfmrReconstruction.from_data` take it there; a missing
  key is no annotations.
- `SfmrReconstruction.clone_with_changes(annotations=...)` replaces the
  section, `None` dropping it. It replaces every kind at once, so a caller
  that changes one kind and keeps the other passes both:
  `clone_with_changes(annotations={**(recon.annotations or {}), "edge": edges})`.
  Whether or not the keyword is passed, the clone's annotations are checked
  against its settled images and cameras, so a clone with fewer images, or with
  a camera whose image is smaller, raises `ValueError` where an endpoint or a
  vertex no longer fits.
- `SfmrReconstruction.annotations` is the section in that form, a new dict
  with new arrays on each read, or `None`. It is what
  `clone_with_changes(annotations=...)` takes, so the annotations of one
  reconstruction are given to another with
  `other.clone_with_changes(annotations=recon.annotations)`, which checks
  them against the other's images and cameras.
- `SfmrReconstruction.annotation_distance_count`, `annotation_edge_count` and
  `edge_vertex_count` are the counts, `0` where the kind is absent.
- `SfmrReconstruction.subset_by_image_indices_with_report(image_indices,
  drop_orphaned_points=False)` is `subset_by_image_indices` and a dict of two, under
  `distances` the counts `endpoints_moved` and `distances_dropped`, and under `edges`
  `vertices_moved`, `vertices_dropped` and `edges_dropped`, all `0` for a
  reconstruction with none of the kind, each with `text`, its sentence above or
  `None`.
- `sfmtool.analysis.merge_edge_annotations(reconstructions, image_mapping)`
  merges the edges of several reconstructions onto one list of images, and
  returns a dict with the merged edges under `edge`, the value of that kind's key
  above or `None`, and the counts `repeated`, `dropped_vertices` and `dropped_edges`
  ([point-correspondence.md](point-correspondence.md#merging-edges-merge_edge_annotations)).
  `merge_distance_annotations` does the same for the distances, under
  `distance`, with `repeated`, `conflicts` and `unmapped`
  ([point-correspondence.md](point-correspondence.md#merging-distances-merge_distance_annotations)).

```python
import numpy as np
from sfmtool.fileio import read_sfmr, write_sfmr

data = read_sfmr("scene.sfmr")
data["annotations"] = {"edge": {
    "vertex_counts": np.array([2], dtype=np.uint32),
    "image_indexes": np.array([0, 3], dtype=np.uint32),
    "vertices_xy": np.array([[120.5, 80.0], [410.0, 96.5]], dtype=np.float32),
    "vertex_tangents_xy": np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32),
    "vertex_sides_left_right": np.array([[1, 0], [1, 1]], dtype=np.uint8),
    "labels": ["roof ridge"],
}}
write_sfmr("scene_with_edge.sfmr", data)
```

## The commands

- **`sfm xform`'s image filters** (`--include-range`, `--exclude-range`,
  `--include-glob`, `--exclude-glob`, `--include-by-distribution`) subset the
  images, and print what the subset moved and dropped of the distances and of the edges
  ([xform-command.md](../../cli/reconstruction/xform/xform-command.md#--include-range-range_expr----exclude-range-range_expr)).
- **The viewer's image delete**, from its menus or over MCP
  (`delete_camera_image`), subsets the images too, and its Action Log
  row, which is also the tool's report, says what it moved and dropped
  ([gui/action-log.md](../../gui/action-log.md)). An edge or a distance on the bench
  is treated the same way, but that what has no other image is taken off the item and
  the rest of the item stays
  ([../bench/editable-annotation.md § "When an image is deleted"](../bench/editable-annotation.md#when-an-image-is-deleted),
  [../bench/editable-measurement.md § "When an image is deleted"](../bench/editable-measurement.md#when-an-image-is-deleted)).
- **SfM Explorer** lists a reconstruction's stored edges in the Scene tree's
  Annotations group, where a click selects one, and reads them over MCP with
  `list_annotations` and `get_annotation`
  ([gui/scene-graph.md § "Tree rows"](../../gui/scene-graph.md#tree-rows),
  [gui/mcp-server.md](../../gui/mcp-server.md#list_annotations--get_annotation)).
  It puts a stored edge on its bench, starts a new one over MCP, edits an item's
  vertices, tangents, side flags and label over MCP and by its gestures, commits an annotation
  item back and deletes a stored edge, each as one undoable version
  ([gui/bench.md § "Annotation items"](../../gui/bench.md#annotation-items)).
- **`sfm merge`** builds its output from parts and merges its inputs' edges
  into it: each vertex takes its image's index in the merged file, and an
  edge that an earlier input also holds is left out. It prints how many edges
  the merged file holds and how many it left out
  ([merge-command.md](../../cli/reconstruction/merge-command.md#edges)).
- **`sfm undistort` and `sfm densify`** build their output from parts and do
  not carry edges: the output holds none, and each prints how many edges its
  input stores
  ([undistort-command.md](../../cli/image-processing/undistort-command.md#edges),
  [densify-command.md](../../cli/reconstruction/densify-command.md#edges)).
  `sfm undistort` writes other images, in which a vertex's pixel and tangent
  are not those of the photograph. `sfm densify` keeps the photographs but
  lists its output's images in the image name order, which its input's need
  not be in, so a vertex's image index would not always name the same image.
  `sfm densify` returns its input unchanged, edges included, when it finds
  no pair to match.
- **`sfm inspect`** prints an `Edges` line for a file that stores edges: how
  many there are, how many vertices they have together, and in how many
  images those vertices are
  ([inspect-command.md](../../cli/reconstruction/inspect-command.md#default-summary)).
- **The range options of `sfm to-colmap-bin` and `sfm to-nerfstudio`, and
  `sfm panorama`**, subset the images on the way to an output that is not a
  `.sfmr` and holds no annotations, and print nothing about them.
- Every other command that saves a loaded reconstruction carries the edges
  by the table above.

## Testing

[`data/tests/annotations.rs`](../../../crates/sfmtool-core/src/reconstruction/data/tests/annotations.rs)
puts three edges on a demo reconstruction and checks them through the
conversion to the file's data and back, a save and a load, the content hash,
a transform, a point filter, a materialised overlay and three image subsets
(every vertex kept and renumbered, a vertex dropped from within an edge, no
edge left), each result saved, verified and read back. That reconstruction has no
patches, so no vertex there has another image to go to; the moves are tested in
[`measurement_endpoint/tests/moved_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/moved_vertex.rs),
and a distance's in
[`moved_endpoint.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/moved_endpoint.rs).
[`sort_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/sort_images/tests.rs)
and
[`add_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/add_images/tests.rs)
check an edge through the sort and through an added image, and
[`point_correspondence/edge_annotations/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/point_correspondence/edge_annotations/tests.rs)
the merge of several reconstructions' edges. The format's
rules are tested in the format crate
([`tests/annotations.rs`](../../../crates/sfmtool-sfmr-format/src/tests/annotations.rs)
and, for the distances and the layout older files store them in,
[`tests/annotations/`](../../../crates/sfmtool-sfmr-format/src/tests/annotations)),
the bindings in
[`test_sfmr_annotations_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_sfmr_annotations_rust_bindings.py)
and
[`test_sfmr_measurements_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_sfmr_measurements_rust_bindings.py),
and the commands' messages in
[`test_stored_edges_in_commands.py`](../../../tests/test_stored_edges_in_commands.py),
with `sfm merge`'s in [`test_merge.py`](../../../tests/test_merge.py) and
`sfm inspect`'s in [`test_inspect.py`](../../../tests/test_inspect.py).

## Non-goals

Outside the bench
([../bench/editable-annotation.md](../bench/editable-annotation.md)), nothing
makes or edits an edge but a caller that builds the columns, and an image
subset, which moves the vertices of the images it drops. A vertex in an image
that `sfm merge` leaves out is not looked for in another image, `sfm merge`
joins no two edges that differ in any vertex, and no command maps an edge
through a change of its images. Each of these is proposed in
[drafts/geometric-annotations.md](../../drafts/geometric-annotations.md#step-plan).
