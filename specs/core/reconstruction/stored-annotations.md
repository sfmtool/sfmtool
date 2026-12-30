# The annotations a reconstruction stores

A reconstruction can hold **geometric annotations**: places a person marked
in the photographs that say where something of the scene is. The one kind is
an **edge**, a polyline drawn along an edge of the scene, each of its
vertices a pixel of one image with the direction of the edge there and the
sides on which there is a surface. The `.sfmr` file stores them in its
`annotations/` section
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#12-annotations-optional-version-21)).
This spec says how a reconstruction in memory holds them, and what each
operation that changes or rewrites a reconstruction does to them, so that no
operation writes a vertex whose image index no longer names its image, and
none leaves an edge out without saying so.

A vertex names its image by index and states everything else, its pixel, its
tangent and its side flags, in that image's own pixel axes. So an operation
that keeps every image at its index carries the edges as they are, whatever
it does to poses, cameras and points, and only an operation that drops
images, puts them in another order or writes other images has a rule of its
own.

## Rust API

The types are the format crate's, in
[annotations.rs](../../../crates/sfmtool-sfmr-format/src/annotations.rs),
re-exported from `sfmtool_core`. A reconstruction holds them in its image
set ([image_set.rs](../../../crates/sfmtool-core/src/reconstruction/data/image_set.rs)),
beside the measurements.

```rust
pub struct AnnotationsData { pub edge: Option<EdgeAnnotationsData> }
impl AnnotationsData {
    pub fn is_empty(&self) -> bool;
    pub fn annotation_edge_count(&self) -> usize;
    pub fn edge_vertex_count(&self) -> usize;
    pub fn set_metadata_counts(&self, metadata: &mut SfmrMetadata);
}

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
impl ImageSet {            // and the same two on SfmrReconstruction
    pub fn annotation_edge_count(&self) -> usize;
    pub fn edge_vertex_count(&self) -> usize;
}
impl SfmrReconstruction { pub fn annotations(&self) -> &AnnotationsData; }
```

The section is one struct with an `Option` per kind, as `MeasurementsData`
is, so that a second kind adds a field and no second layout, and the default
value is a reconstruction with no annotations. The columns stay flat arrays
in their on-disk shapes, since that is what the file, the hash and Python
exchange; `rows` and `from_rows` are for code that works edge by edge.
`rows` does not panic on columns that disagree in length, which only a value
built by hand has: it gives each edge the vertices that are there.

The annotations are in the image set because every rule they are checked by
is about the images: `validate_annotations` takes each image's camera and
the cameras, and refuses what the format refuses. A load checks them
(`SfmrReconstruction::from_sfmr_data`), and a save checks them again in the
writer, so a value changed by hand into something the format refuses is
refused when it is saved, with an error and no file.

## What each operation does to the edges

| Operation | The edges |
|-----------|-----------|
| Load and save (`from_sfmr_data`, `to_sfmr_data`, `save`, and so `sfm ws upgrade`) | Carried as they are, with `annotation_edge_count` in the metadata set from them |
| `apply_se3_transform`, a point filter, a bundle adjustment, a change of camera model, and any other edit of poses, cameras or points | Carried as they are: none of them moves a pixel of an image |
| `EditedReconstruction::materialize` | The value's: its own where an edit set them (`with_annotations`), and otherwise the base's ([edited-reconstruction.md](edited-reconstruction.md#annotations-of-the-values-own)) |
| `commit_annotation`, `delete_annotation` | One row replaced, appended or removed, the others as they are, in a value that shares its base ([../bench/editable-annotation.md](../bench/editable-annotation.md)) |
| `add_images` | Carried as they are: the existing images keep their indexes |
| `subset_by_image_indices` | Each vertex in a kept image takes its image's new index; a vertex in a dropped image is dropped; an edge left with fewer than two vertices is dropped whole |
| `sort_images_by_name` | Each vertex takes its image's new index, through the subset; nothing is dropped |
| `merge_annotations`, for a merge of several reconstructions | Each vertex takes its image's index among the merged images; a vertex in an image the merge leaves out is dropped, and an edge left with fewer than two vertices is dropped whole; an edge that an earlier input also holds is left out ([point-correspondence.md](point-correspondence.md#merging-edges-merge_annotations)) |

**An image subset.** A kept vertex keeps its pixel, its tangent and its side
flags, which do not depend on its neighbours, and the kept vertices and
edges keep their order. Where a vertex is dropped from within an edge, the
vertices before and after it become neighbours, joined by a segment nobody
drew. With no edge left, the reconstruction holds no annotations and its
metadata no count.

`subset_by_image_indices` returns the reconstruction and no count of what it
dropped. A caller that tells a person compares `annotation_edge_count` and
`edge_vertex_count` before and after the call: the vertices that are gone
are those in dropped images and those of the edges dropped whole. The
function has more than sixty call sites, nearly all of which hold no edges
or drop no image, so the two callers that report read two numbers and the
rest are unchanged.

## Python bindings

The section crosses to Python as a dict with one key per kind present,
`{"edge": {...}}`, or `None` when there are no annotations. The edge dict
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
  section, `None` dropping it. Whether or not the keyword is passed, the
  clone's edges are checked against its settled images and cameras, as its
  measurements are, so a clone with fewer images, or with a camera whose
  image is smaller, raises `ValueError` where a vertex no longer fits.
- `SfmrReconstruction.annotations` is the section in that form, a new dict
  with new arrays on each read, or `None`. It is what
  `clone_with_changes(annotations=...)` takes, so the edges of one
  reconstruction are given to another with
  `other.clone_with_changes(annotations=recon.annotations)`, which checks
  them against the other's images and cameras.
- `SfmrReconstruction.annotation_edge_count` and `edge_vertex_count` are the
  two counts, `0` with no edges. `annotation_edge_count` is the edge kind's
  count, as `distance_measurement_count` is the distance kind's.
- `sfmtool.analysis.merge_annotations(reconstructions, image_mapping)`
  merges the edges of several reconstructions onto one list of images, and
  returns a dict with the merged `annotations` in the same form and the
  counts `repeated`, `dropped_vertices` and `dropped_edges`
  ([point-correspondence.md](point-correspondence.md#merging-edges-merge_annotations)).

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
  images, and print what the subset dropped of the edges
  ([xform-command.md](../../cli/reconstruction/xform/xform-command.md#--include-range-range_expr----exclude-range-range_expr)).
- **The viewer's image delete** subsets the images too, and its Action Log
  row says what it dropped
  ([gui/action-log.md](../../gui/action-log.md)).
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
  `.sfmr` and holds no edges, and print nothing about them.
- Every other command that saves a loaded reconstruction carries the edges
  by the table above.

## Testing

[`data/tests/annotations.rs`](../../../crates/sfmtool-core/src/reconstruction/data/tests/annotations.rs)
puts three edges on a demo reconstruction and checks them through the
conversion to the file's data and back, a save and a load, the content hash,
a transform, a point filter, a materialised overlay and three image subsets
(every vertex kept and renumbered, a vertex dropped from within an edge, no
edge left), each result saved, verified and read back.
[`sort_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/sort_images/tests.rs)
and
[`add_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/add_images/tests.rs)
check an edge through the sort and through an added image, and
[`point_correspondence/annotations/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/point_correspondence/annotations/tests.rs)
the merge of several reconstructions' edges. The format's
rules are tested in the format crate
([`tests/annotations.rs`](../../../crates/sfmtool-sfmr-format/src/tests/annotations.rs)),
the bindings in
[`test_sfmr_annotations_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_sfmr_annotations_rust_bindings.py),
and the commands' messages in
[`test_stored_edges_in_commands.py`](../../../tests/test_stored_edges_in_commands.py),
with `sfm merge`'s in [`test_merge.py`](../../../tests/test_merge.py) and
`sfm inspect`'s in [`test_inspect.py`](../../../tests/test_inspect.py).

## Non-goals

Outside the bench
([../bench/editable-annotation.md](../bench/editable-annotation.md)), nothing
makes or edits an edge but a caller that builds the columns. SfM Explorer
starts an edge and adds a vertex to one over MCP only: it has gestures that move,
turn, flag and remove a vertex, and none that places one. It draws an edge in
Image Detail and not in the 3D view. No reader
gives a vertex a 3D position. A vertex in a dropped
image is not looked for in another image, `sfm merge` joins no two edges
that differ in any vertex, and no command maps an edge through a change of
its images. Each of these is proposed in
[drafts/geometric-annotations.md](../../drafts/geometric-annotations.md#step-plan).
