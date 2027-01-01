# Annotation View

An **annotation** is something a person marks in the photographs of a
reconstruction. It has a **kind**, *distance* or *edge*, and **vertices**, the
places marked ([GLOSSARY.md § "Annotations"](../GLOSSARY.md#annotations)). The
**Annotation View** panel shows one, stored or on the bench.

A measurement is an annotation whose kind states a real-world quantity. A
distance measurement is a length, such as one taken with a tape measure,
between its two vertices, the **endpoints**, each a pixel in one image. SfM
Explorer shows these measurements so a person can see whether the
reconstruction agrees with them. If the reconstruction has a physical unit, the
question is how far off its distance is. If it has none, the question is what
scale the measurement would give it. The Scene tree lists a reconstruction's
measurements, one row each, and the panel shows one of them: where each endpoint sits in its photograph, which point of the
reconstruction it lands on and how that was decided, and what the
reconstruction makes of the length between them. The 3D position of an
endpoint comes from
[core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md).

An **edge** states no quantity and says only where something is: a polyline
along an edge of the scene, each of its vertices a pixel in one image. It is a
line fixed on the object, such as a table's border, and not the outline of a
rounded surface, which moves with the camera
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#edges-annotationsedge)). The
panel lists its vertices. For an edge on the bench each has the controls that edit it,
and the panel sets the edge's label and commits, renames or discards it (§ "The
edge"). Image Detail draws the selected edge and the one
being edited on the photograph, with the direction of the edge at each vertex
and the sides that have a surface. On the one being edited a person drags a
vertex or the arrow of its direction and removes a vertex there (§ "Drawing
edges"), and sets its image, its pixel and its sides in the panel (§ "Setting a
vertex by hand"). The panel also turns on the tool that draws an edge in Image
Detail (§ "Adding vertices"). The 3D view draws the same edges at
the positions read from their vertices (§ "Edges in the 3D view").

A measurement is edited on the bench, as a track is ([bench.md](bench.md)): a
double-click on its row puts it on the bench as an item and focuses it, the
panel's **Edit** box shows that item with its readings taken live from it, and
*Commit* writes it back into the file in one step. While the toolbar's
**Auto-Commit** is ticked, as it is at launch, each step on a measurement or an
edge is committed with it instead, in the same version (§ "Auto-Commit"). The
edited mode's header
sets the item's label and its stated distance, and each endpoint block sets
its endpoint's image and pixel in fields or switches it to another photograph
that shows the same place. Image Detail's context menu and the 3D view's point
menu set an endpoint too, to a pixel of the photograph shown or to the pixel
that shows the spot right-clicked on a point's patch. Each is a bench step. A
new measurement starts from the same two menus, with its first endpoint at the
pixel or point they were opened on, and is finished with the same steps. Deleting a stored measurement is a direct
edit from its row's menu. The 3D view and Image Detail draw the selected
measurement and the item being edited, every measurement where a display option
asks for it, and an arrow to the selected one when it is off screen; the item's
marks in Image Detail are handles that set an endpoint's pixel
(§ "Drawing measurements").

Related specs: [track-view.md](track-view.md) (the panel this one is modelled
on, and the crops it reuses), [bench.md](bench.md) § "Measurement items" (the
item, its origin and its commit, in the viewer) and
[core/bench/editable-measurement.md](../core/bench/editable-measurement.md)
(in core), [scene-graph.md](scene-graph.md) (the tree the
rows go in), [panel-layout.md](panel-layout.md) (the tab),
[edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)
(scaling the reconstruction by the median of every measurement's factor, from
the reconstruction row's menu), [mcp-server.md](mcp-server.md) (the tools), and
[formats/sfmr-file-format.md](../formats/sfmr-file-format.md) § 10
"Measurements" (what the file stores).

## Interface

The code is in
[annotations/distance.rs](../../crates/sfm-explorer/src/annotations/distance.rs) (the
reference, the readings and their text, and an item's live readings),
[annotation_view.rs](../../crates/sfm-explorer/src/annotation_view.rs) (the
panel and a measurement's body),
[annotation_view/edge.rs](../../crates/sfm-explorer/src/annotation_view/edge.rs)
(what it shows of an edge),
[viewer_3d/edges.rs](../../crates/sfm-explorer/src/viewer_3d/edges.rs)
(the edges the 3D view draws),
[bench/annotation.rs](../../crates/sfm-explorer/src/bench/annotation.rs)
(putting an annotation on the bench, its label, the commit and the delete),
[bench/annotation/distance.rs](../../crates/sfm-explorer/src/bench/annotation/distance.rs)
(starting a measurement, its stated distance and its endpoints),
[scene_graph/annotations.rs](../../crates/sfm-explorer/src/scene_graph/annotations.rs)
(the Scene tree group),
[mcp/annotations.rs](../../crates/sfm-explorer/src/mcp/annotations.rs) (the
tools for either kind) with
[mcp/annotations/distance.rs](../../crates/sfm-explorer/src/mcp/annotations/distance.rs)
(the tools for distances alone), and, for the drawing,
[measurement_marks.rs](../../crates/sfm-explorer/src/measurement_marks.rs)
(which measurements are drawn, the marks and lines on screen, their hit test,
the press and the indicator, shared by both views),
[viewer_3d/measurements.rs](../../crates/sfm-explorer/src/viewer_3d/measurements.rs)
(where the 3D view puts them, and the instances its scene pass draws them with) and
[image_detail/measurements.rs](../../crates/sfm-explorer/src/image_detail/measurements.rs)
(where Image Detail puts them, and the handle drag).

```rust
/// One stored distance of one loaded reconstruction.
pub(crate) struct DistanceRef {
    pub(crate) recon: ReconId,
    pub(crate) index: u32, // the row within the distances
}

pub(crate) enum EndpointSide { A, B } // endpoint 0 and 1 of the format

/// The kinds (annotations.rs): `name()` is `distance` or `edge`, as on the
/// wire.
pub(crate) enum AnnotationKind { Distance, Edge }

/// A stored annotation of either kind (annotations.rs). `From` takes each
/// kind's own reference, which the calls below accept as `impl Into`.
pub(crate) enum AnnotationRef {
    Distance(DistanceRef),
    Edge(EdgeRef), // the node and the row
}

// on AppState, beside selected_point
pub(crate) selected_annotation: Option<AnnotationRef>,
pub(crate) selected_vertex: Option<SelectedVertex>, // bench.md § "The selected vertex"

impl AppState {
    /// The selected annotation where it is a measurement, and where it is an
    /// edge.
    pub(crate) fn selected_distance(&self) -> Option<DistanceRef>;
    pub(crate) fn selected_edge(&self) -> Option<EdgeRef>;
    pub(crate) fn select_annotation(&mut self, annotation: impl Into<AnnotationRef>);
    pub(crate) fn select_vertex(&mut self, annotation: impl Into<AnnotationRef>, vertex: usize);
    /// A click (G1): `select_annotation`, or on the one selected a Ctrl-click
    /// deselects it and its vertex.
    pub(crate) fn click_annotation(&mut self, annotation: impl Into<AnnotationRef>, click: Click);
    /// A click (G1): `select_vertex`, or on the one selected a Ctrl-click
    /// deselects the vertex alone.
    pub(crate) fn click_vertex(&mut self, annotation: impl Into<AnnotationRef>, vertex: usize,
                               click: Click);
    pub(crate) fn prune_selected_annotation(&mut self);

    // The bench (bench.md § "Measurement items").
    pub(crate) fn put_annotation_on_bench(&mut self,
                                          annotation: impl Into<AnnotationRef>)
        -> Result<PutAnnotation, String>;
    /// A new item with endpoint A at `pixel` of `image`, focused
    /// (§ "Creating a measurement"); its label, and what became of the commit
    /// Auto-Commit makes with it, come back.
    pub(crate) fn start_measurement(&mut self, image: ImageRef, pixel: [f64; 2])
        -> Result<MeasurementStarted, String>;
    /// Image Detail's New Measurement from Here: the start, then Annotation
    /// View raised beside `from`; a refusal one failed row.
    pub(crate) fn start_measurement_here(&mut self, image: ImageRef, pixel: [f64; 2],
                                         from: Tab);
    /// The 3D view's: the same, at the pixel that shows the spot right-clicked.
    pub(crate) fn start_measurement_at_point(&mut self, spot: PointSpot, from: Tab);
    /// Why the 3D view's entry is greyed, by node.
    pub(crate) fn measurement_start(&self) -> MeasurementStart;
    /// The panel's Edit box (§ "The Edit box").
    pub(crate) fn set_annotation_editing(&mut self, id: ReconId, on: bool)
        -> Result<(), String>;
    pub(crate) fn commit_bench_annotation(&mut self, id: ReconId, label: &str)
        -> Result<AnnotationCommitted, String>;
    /// The toolbar's Auto-Commit box, and the wire's
    /// set_annotation_auto_commit (§ "Auto-Commit"): a tick's commit comes
    /// back.
    pub(crate) fn set_annotation_auto_commit(&mut self, on: bool)
        -> Option<Result<AnnotationCommitted, String>>;
    /// Whether the item holds what its row does not: what shows Commit while
    /// Auto-Commit is ticked.
    pub(crate) fn annotation_uncommitted(&self, id: ReconId, label: &str) -> bool;
    /// The header's fields (§ "The label and the stated distance").
    pub(crate) fn set_bench_annotation_label(&mut self, id: ReconId, label: &str,
                                              to: &str) -> Result<AnnotationStepped, String>;
    pub(crate) fn set_bench_stated_distance(&mut self, id: ReconId, label: &str,
                                                 text: &str)
        -> Result<StatedDistanceSet, String>;
    /// A row of the Switch image… popup (`EndpointMove::Switch`), and the
    /// fields, the menus and the wire's set_bench_distance_endpoint
    /// (`EndpointMove::Set`) (§ "Switching an endpoint's image", § "Setting an
    /// endpoint by hand").
    pub(crate) fn set_bench_distance_endpoint(&mut self, id: ReconId, label: &str,
                                                 side: EndpointSide, image: u32,
                                                 pixel: [f64; 2], how: EndpointMove)
        -> Result<AnnotationStepped, String>;
    /// The fields and Image Detail's Set Endpoint … Here: the step with
    /// `EndpointMove::Set`, a refusal one failed row.
    pub(crate) fn set_endpoint(&mut self, set: &EndpointSet);
    /// The 3D view's Set Endpoint … Here: the same, at the pixel that shows the
    /// spot right-clicked.
    pub(crate) fn set_endpoint_at_point(&mut self, spot: PointSpot, side: EndpointSide);
    /// The focused measurement item as the two menus see it, or `None`.
    pub(crate) fn endpoint_target(&self) -> Option<EndpointTarget>;
    pub(crate) fn delete_annotation(&mut self, annotation: impl Into<AnnotationRef>)
        -> Result<(), String>;
    /// Select vertex `vertex` of the focused annotation item, as
    /// `select_vertex` does for a stored row.
    pub(crate) fn select_item_vertex(&mut self, id: ReconId, vertex: usize);
    /// A click on a block, a row or a mark of the focused item (G1):
    /// `select_item_vertex`, or on the one selected a Ctrl-click deselects
    /// the vertex alone.
    pub(crate) fn click_item_vertex(&mut self, id: ReconId, vertex: usize, click: Click);
}

/// The readings of the version a node shows, resolved once per version.
pub(crate) fn readings(node: &SceneNode) -> Arc<MeasurementReadings>;
pub(crate) fn distance_result(
    row: &DistanceRow,
    resolved: &ResolvedDistanceMeasurement,
    world_space_unit: Option<&str>,
) -> DistanceResult;
/// A version's stored distance rows, read from the value's annotations.
pub(crate) fn distance_rows(annotations: &AnnotationsData) -> Vec<DistanceRow>;
/// A measurement item's live readings against a version.
pub(crate) fn item_reading(edited: &EditedReconstruction,
                           item: &EditableMeasurement) -> ItemReading;
/// A point's reference pixel (§ "The spot under the pointer"), or the
/// sentence saying why it has none.
pub(crate) fn reference_pixel(edited: &EditedReconstruction, point: u32)
    -> Result<ReferencePixel, String>;
/// Where on a point the 3D view's point menu was opened: the point, and the
/// texel of its drawn square under the pointer, or `None`.
pub(crate) struct PointSpot { pub(crate) point: PointRef, pub(crate) texel: Option<[f64; 2]> }
/// The pixel of the reference image that shows `texel`, else the reference
/// pixel; refused as `reference_pixel` is.
pub(crate) fn spot_pixel(edited: &EditedReconstruction, point: u32,
                         texel: Option<[f64; 2]>) -> Result<ReferencePixel, String>;
/// The texel of a patch frame's square, drawn at `surfel_scale`, that a ray
/// meets, in the reconstruction's own coordinates; `None` off the square, on
/// its back, or grazing it. Where the point is drawn as its measured surface
/// (`surface`), the texel where the ray first meets that surface from above.
pub(crate) fn texel_under_ray(patch_frame: &OrientedPatch,
                              surface: Option<&PatchSurfaceHeights>,
                              origin: Point3<f64>, direction: Vector3<f64>,
                              surfel_scale: f64)
    -> Option<[f64; 2]>;

// on AppState: Annotation View's Auto-Commit, ticked at launch
pub(crate) annotation_auto_commit: bool,

// bench/annotation.rs
/// The row a commit wrote, of either kind.
pub(crate) struct AnnotationCommitted {
    pub(crate) annotation: AnnotationRef,
    pub(crate) replaced: bool, // a stored row, rather than one appended
    pub(crate) changed: bool,  // whether a version was pushed
}
/// What became of the commit Auto-Commit makes with a step on an item of
/// either kind (§ "Auto-Commit").
pub(crate) enum AutoCommit {
    NotAsked,                       // the box clear, or the step pushed no version
    Committed(AnnotationCommitted), // the row the item was committed under
    Refused(String),                // the step stands on the bench alone
}
/// What setting a label or an endpoint left; `StatedDistanceSet` carries the
/// same `commit` beside the distance it set.
pub(crate) struct AnnotationStepped { pub(crate) changed: bool, pub(crate) commit: AutoCommit }

// bench/annotation/distance.rs
pub(crate) struct MeasurementStarted { pub(crate) label: String, pub(crate) commit: AutoCommit }
/// What a gesture that sets an endpoint outright asks for.
pub(crate) struct EndpointSet {
    pub(crate) node: ReconId,
    pub(crate) item: String, // the item's label on the bench
    pub(crate) side: EndpointSide,
    pub(crate) image: u32,
    pub(crate) pixel: [f64; 2],
}
/// The focused measurement item, as the two menus see it.
pub(crate) struct EndpointTarget { pub(crate) node: ReconId, pub(crate) item: String, .. }
impl EndpointTarget {
    /// Why the entries are greyed on `node`, or `None`.
    pub(crate) fn refusal_on(&self, node: ReconId) -> Option<String>;
    /// The 3D view's entries: the pixel that shows `spot`, or why not.
    pub(crate) fn at_point(&self, scene: &[SceneNode], spot: PointSpot)
        -> Result<ReferencePixel, String>;
}
/// "New Measurement from Here", in both menus.
pub(crate) const NEW_MEASUREMENT_HERE_LABEL: &str;
/// Why a step on each node's bench is refused, as the 3D view's New
/// Measurement from Here sees it.
pub(crate) struct MeasurementStart { .. }
impl MeasurementStart {
    /// The pixel that shows `spot`, or why the entry is greyed.
    pub(crate) fn at_point(&self, scene: &[SceneNode], spot: PointSpot)
        -> Result<ReferencePixel, String>;
}

// measurement_marks.rs
/// A stored row, or the focused item by its label on its node's bench.
pub(crate) enum DrawnId { Stored(DistanceRef), Item { node: ReconId, label: String } }
/// What one view draws this frame, in draw order: the others, the selected
/// measurement, the focused item.
pub(crate) struct MeasurementLayer { pub(crate) drawn: Vec<DrawnMeasurement> }
impl AppState {
    /// With that view's Show all measurements.
    pub(crate) fn measurement_layer(&self, show_all: bool) -> MeasurementLayer;
    /// Everything that layer is built from.
    pub(crate) fn measurement_layer_key(&self, show_all: bool) -> MeasurementLayerKey;
}
/// A view's layer and the key it was built on.
pub(crate) struct MeasurementLayerCache { .. }
impl MeasurementLayerCache {
    /// Build the layer again only when the key differs from the last one.
    pub(crate) fn update(&mut self, state: &AppState, show_all: bool);
    pub(crate) fn layer(&self) -> &Arc<MeasurementLayer>;
}
/// What a click, a double-click or a handle drag asks of the app.
pub(crate) enum MeasurementGesture {
    Select(DrawnId, Click),
    SelectEndpoint(DrawnId, EndpointSide, Click),
    LookThrough(DrawnId, EndpointSide),
    SetEndpoint(EndpointSet),
    // On an edge drawn in Image Detail.
    SelectEdge(EdgeRef, Click),
    // A vertex of the stored edge, or, with `None`, of the focused edge item.
    SelectVertex(Option<EdgeRef>, VertexTarget, Click),
    LookThroughVertex(Option<EdgeRef>, VertexTarget),
    // A released drag of a mark or a tip of the focused edge item.
    EditEdge { node: ReconId, item: String, step: EdgeStep },
}
/// A drawn vertex of an edge under the pointer, by its mark or, with `tip`,
/// by the tip of its arrow.
pub(crate) struct VertexTarget {
    pub(crate) index: usize,
    pub(crate) image: ImageRef,
    pub(crate) pixel: [f64; 2],
    pub(crate) tip: bool,
}
```

Each view holds a `MeasurementLayerCache` (`Viewer3D::measurements`,
`ImageDetail::measurements`), and the dock brings it up to date every frame
with that view's *Show all measurements*, as it hands the 3D view its bench
figure, because the views are handed `&mut` into the state further down the
same call. The cache builds the layer again only when the layer's key
(`MeasurementLayerKey`) differs from the one it was last built on, so a frame
in which nothing it is drawn from has changed resolves no endpoint and formats
no hover text. The key holds *Show all measurements*, the selected measurement
and endpoint, the focused measurement item (its node, its label on the bench,
its `Arc`, which a step on it replaces, and whether its bench takes edits now,
which says whether its marks are handles), and each visible node and the
focused item's node: its visibility, its version's document serial (which the
stored rows, their readings, the item's reading and the reconstruction's
`world_space_unit` follow), its display transform and its tint. The label is
there because a rename keeps the item's `Arc`; the bench's editability because
a task starting or finishing on the node changes it with nothing else. The
camera is not in the key: the layer holds world positions and pixels, and
each view places them on screen every frame. The layer is view-independent
but for *Show all measurements*, so each view keeps its own cache rather than
the two sharing one that would build again whenever their options differ.
A view reports a gesture back and the dock applies
it (`TabContext::apply_measurement_gesture`), through the same calls an
endpoint block's click and double-click make, so a mark and a block cannot
disagree (G8):

```rust
// A click on endpoint B's mark of distance #2, in either view.
MeasurementGesture::SelectEndpoint(DrawnId::Stored(DistanceRef::new(id, 2)),
                                   EndpointSide::B, Click::Select)
// applied as
state.click_vertex(DistanceRef::new(id, 2), EndpointSide::B.index(), Click::Select);
```

On the focused item a mark's click is applied through
`AppState::click_item_vertex`, as the click on the item's endpoint block is,
and a click on the item's line asks for nothing.

The reference pixel and the spot's pixel are in
[annotations/distance.rs](../../crates/sfm-explorer/src/annotations/distance.rs) rather than
beside the 3D view's menu because three things read the reference pixel: the
menu's *Set Endpoint … Here* entries, its *New Measurement from Here*, and the
wire's `get_point_reference_pixel`. The texel-to-pixel mapping itself is
core's `texel_pixel`, the one `endpoint_views` offers its views through.

The reference carries the kind because each kind's rows are numbered within
their own subsection of the file, and a later kind would otherwise reuse the
same indexes. A click on a Scene tree row or on a link in the panel's empty
state goes through `AppState::click_annotation`, and a click on an endpoint
block or a vertex row through `AppState::click_vertex`, the G1 path that tells
a Ctrl-click from a click. Their click, and the
`select_annotation` tool without and with its `vertex` argument, select
through `AppState::select_annotation` and `AppState::select_vertex`, so the
gestures and the wire cannot disagree:

```rust
// A row click.
state.click_annotation(DistanceRef::new(id, 2), Click::Select);
// A click on endpoint A's block.
state.click_vertex(DistanceRef::new(id, 2), EndpointSide::A.index(), Click::Select);
// The select_annotation tool with vertex 0, which is endpoint A.
state.select_vertex(DistanceRef::new(id, 2), 0);
```

## The selection

An annotation is selected the way a point is: one selected annotation in the
whole viewer, of either kind, inside the selected reconstruction.
`AppState::selected_annotation` holds it as an `AnnotationRef`, and
`AppState::selected_distance()` and `AppState::selected_edge()` read it where
only one kind is wanted. Selecting an annotation replaces the selected one and
clears the selected vertex, by every gesture, step and tool that selects
one: a click on a row, on a link in the panel's empty state or on its
line in a view, the `select_annotation` tool, a
put on the bench, a commit, which selects the row it wrote, and focusing an
item. The Action Log takes the one `Selected …` row of the new selection and
no `Deselected …` row for the one it replaced, as selecting a point while
another point is selected does. So with *Show all measurements* off, selecting
an edge stops the views drawing the measurement that was selected
(§ "Drawing measurements").

**Selecting an annotation selects it and its reconstruction, and nothing
more.** Selecting the reconstruction keeps the other selections inside it, as
selecting a reconstruction does. No vertex's image nor its point is
selected, so the 3D view and Image Detail stay where they are.
An annotation the version on screen does not
hold selects nothing.

**Selecting a vertex is selecting an observation.** A vertex, an endpoint of a
distance or a vertex of an edge, is a pixel
in one photograph, as an observation is, so a click on its block or row does what a
click on a Track View row does: it selects the annotation, then the vertex's
image with its pixel for Image Detail to reveal (`AppState::reveal_in_image`),
then the vertex. The 3D viewer, the Image Browser and Image Detail follow the
image, and the selected point is left alone. An endpoint that is not placed is
selected with no image. One vertex is selected at a time, of the focused
annotation item or else of the selected annotation, and
[bench.md](bench.md) § "The selected vertex" says what keeps, moves and clears it.

**The selection follows the version.** Measurements are never renumbered by a
point edit. Deleting an image moves each endpoint in it to another image that sees
the same place, drops the measurements with an endpoint that has none, and
renumbers the rows after them, as `SfmrReconstruction::subset_by_image_indices`
does, and deleting a measurement drops its row and renumbers the rows after
it; the selection moves with its measurement, or is cleared where its
measurement was dropped. Each such
version keeps that renumbering as its measurement map
([document-model.md](document-model.md)), and **an undo or a redo carries the
selection across it** (`AppState::follow_annotation_step`): an undo of the
delete puts the selection back on the measurement that was selected, at the
row it holds again, and a redo moves it down once more. A row the step being
redone drops clears the selection. When the move ends, and again every frame
before the panels draw, `AppState::prune_selected_annotation` clears a
selection whose row the version on screen does not hold, such as one on a row
an undone commit had appended. A cleared selection stays cleared when a later
step brings the row back, except while an annotation item is focused and its
origin was the selection (or both were none, its row gone) before the move:
the selected annotation is then the item's origin at the cursor, so an undo
or a redo that brings the origin's row back selects it again, with no Action
Log row beside the move's own. A selection the person cleared while the item
stayed focused stays cleared across an undo or a redo.

An edge is followed in the same way, each kind by the row map of its own. An
edit that renumbers the edges' rows and not the measurements', such as
deleting an edge, leaves a selected measurement on its row, and an
image delete, which renumbers both kinds, moves a selected measurement by the
measurement rows and a selected edge by the annotation rows.

## The readings

Every row, the panel and the wire read the same readings: one call to core's
`resolve_distance_measurements`, with the default options, per version. The
result is kept on the node (`SceneNode::measurement_readings`) keyed by the
version's document serial, so a bench step, which shares its predecessor's
document half, reads the same value, and a version is never resolved twice in
a row. It is a pass over the endpoints' images' observations, well under a
second, so it runs on the GUI thread when a version first needs it.

Every distance is read in the file's own coordinates. The node's display
transform is view state and never scales a reading, so a node drawn under a
scaled alignment still reports the file's own error.

A measurement may state no distance and may have an endpoint not placed, as
the file allows
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#distances-annotationsdistance)).
One with both endpoints and no stated distance is a ruler: it reads the
reconstruction's distance between two places, which is what a person wants
once the reconstruction has a scale. A distance measurement's result
(`DistanceResult`) is exactly one of:

- **Both endpoints finite, no stated distance.** The reconstructed distance
  alone, in the file's `world_space_unit`, or in scene units (`su`) where it
  declares none.
- **Both endpoints finite, the file declares a `world_space_unit`.** The
  reconstructed distance in the measurement's own unit (the file's unit
  converted through metres), the error `reconstructed − stated` in that unit
  and as a percentage of the stated distance, and the scale the measurement
  implies, `stated / reconstructed`.
- **Both endpoints finite, no unit.** The reconstructed distance in scene units
  (`su`), and the length one scene unit stands for in the measurement's unit,
  `stated / reconstructed`, which is the factor `Scale to Median Measurement`
  and `sfm xform --scale-to-median-measurement` would apply were this the only
  measurement.
- **An endpoint not placed.** The first side not placed, `A` before `B`.
- **An endpoint refused.** The first refused side, where both are placed.
- **An endpoint at infinity.** The first side at infinity, where neither is
  refused.

The two cases with a stated distance need one; the rest do not read it. An
endpoint not placed is reported first, as core's scale reports it
([core/reconstruction/measurement-scale.md](../core/reconstruction/measurement-scale.md)),
and a refusal before a point at infinity because the refusal is the one a
person can act on.

## The Scene tree's Annotations group

A fixed group node under each reconstruction whose version on screen stores
annotations of either kind, after the Points group and before the Bench groups.
[scene-graph.md](scene-graph.md) § "Tree rows" specifies the group, its edges'
rows and the gestures on a row of either kind; this section adds what a
distance's row says and does:

```
├── Reconstruction "dino"
│   ├── Points (23,412)
│   ├── Annotations (7)
│   │   ├── Distance #0  ear to ear  12 cm  → 11.94 cm  −0.5%
│   │   ├── Distance #1  nose to tail  31.5 cm  → 31.71 cm  +0.7%
│   │   ├── Distance #2  paw width  4.2 cm  ⚠ endpoint B: no patch reaches the pixel
│   │   ├── Distance #3  tail  8 cm  → 7.96 cm  −0.5%
│   │   ├── Distance #4  measurement 1  → 22.81 cm
│   │   ├── Edge #0  ridge  3 vertices in 2 images
│   │   └── Edge #1  sill  2 vertices in 1 image
│   ├── Bench Points (2)
```

- The group's count is the number of annotations of both kinds, and the group
  is absent when there are none. It opens expanded.
- The rows sit directly under the group, the distances first and then the
  edges, each in stored order. An index counts the rows of its own kind, as the
  file does.
- A distance's row names its kind and index, then its label (left out when it is
  empty, which only a value built by hand holds), its stated distance (left
  out where there is none), and the reading: with a unit, the reconstructed
  distance in the measurement's own unit to four significant digits and the
  signed error as a percentage; without one, the reconstructed distance in
  scene units (`0.317 su`); with no stated distance, the reconstructed
  distance alone, in the file's unit to four significant digits (`→ 11.94 cm`)
  or in scene units. An endpoint not placed shows `endpoint B: not placed` in
  place of the reading; an endpoint with no position puts a warning mark, the
  side and the refusal's short form there; an endpoint at infinity shows `∞`.
  The row's hover text gives each endpoint's image and pixel, or that it is
  not placed, how far an extrapolated one is past its patch
  (`Extrapolated 0.052 patch widths past the patch's border`, or `… past the
  edge of the patch's measured surface`), the whole refusal
  sentence for an endpoint that has no
  position, and what `su` means where the file has no unit.

The gestures on a distance's row follow the interaction rules of
[interaction-rules.md](interaction-rules.md):

- **Click** (G1): select the measurement and its reconstruction, and nothing
  more (§ "The selection").
- **Double-click** (G2, a stored annotation): put it on the bench and focus
  it, or focus its item where it is on the bench already, which selects it
  (`AppState::put_annotation_on_bench`, § "The Edit box"); raise Annotation
  View beside the tree through `show_panel_beside` (G9); and frame the
  measurement in the 3D view: the view keeps its orientation and moves so that
  its finite endpoints are inside the middle half of the viewport, the orbit
  target on their centroid (`Viewer3D::frame_keeping_orientation`). A
  measurement with one finite endpoint centres it at the orbit distance the
  view had, and one with none leaves the view where it is. An edge's vertices
  that have a finite position are framed in the same way. The raise is a
  layout operation, so the double-click is kept for
  `SceneGraphPanel::take_annotation_open` and applied by `app.rs` once the
  dock is back in the state (`app::apply_annotation_open`). A put refused
  while a background task holds the node is one failed row, and nothing is
  raised or framed.
- **Right-click** (G3): opens the row's menu: *Edit on
  Bench*, which is the double-click, and *Delete*, which deletes the stored
  measurement (§ "Deleting a measurement"), greyed with the reason while a
  background task or a camera model proposal holds the node.

The selected measurement's row is drawn selected.

## Placement

A dock tab, `Tab::AnnotationView`, titled **Annotation View** and named
`annotation_view` in the layout file and on the wire. Its home is the
top-right group with Track View, after it: `[TrackView, AnnotationView,
IntrinsicsDetail]`, which is also the default layout's leaf, with Track View in
front. A measurement is read beside the picture, as a track is. The layout
file's list of panel names includes `annotation_view`; the name is a value a
leaf holds, so `LAYOUT_VERSION` does not change and a layout written before the
panel existed loads with it closed ([panel-layout.md](panel-layout.md)
§ "Validation").

## What the panel shows

**No reconstruction loaded**: one line saying so.

Otherwise the panel opens with the **Edit** box (§ "The Edit box"), and under
it one of these. There is one selection and at most one focused item, so they
exclude each other:

| The state | The panel shows |
|---|---|
| A measurement item focused, the box ticked | The item with the controls that edit it (§ "The edited mode") |
| An edge item focused, the box ticked | The item's toolbar, header and vertices (§ "The edge") |
| A stored measurement selected, the box clear | The header, then the body for its kind, read-only, as below |
| A stored edge selected, the box clear | Its header and its vertices, read-only (§ "The edge") |
| A new edge being started, the box ticked | `New edge`, and that its first vertex is to be dragged in Image Detail (§ "Adding vertices"), whatever is selected |
| No annotation selected | `No annotation selected`, then the lists below |

With an edge item focused, a new edge being started or no annotation selected, *Add
vertices* is under the **Edit** box, above whatever scrolls, and while it is on the
sides of the next vertex are under it (§ "Adding vertices").

**No annotation selected**: the reconstruction's measurements, then its edges,
each listed as the Scene tree lists it, as a link that selects it, so the panel
is usable without the tree. A click on a link is a click on the tree's row
(G1). A kind the reconstruction stores none of has no list, and where it stores
neither, one line says so. The lists scroll together, so a long list of
measurements does not put the edges out of reach.

### The header

- The kind and index (`Distance #2`) and the reconstruction's label.
- The label, or *No label* for an empty one, which only a value built by hand
  holds.
- For a distance, the stated distance and its unit, or *No stated distance* in
  grey where it states none.
- A line comparing this measurement with the others of its kind in the same
  reconstruction, when at least two have a reading: the median length of one
  scene unit they imply (`sfmtool_core::numeric::median` of `stated /
  scene_distance`, in metres, shown in this measurement's unit) and this
  measurement's deviation from it (`Median over 4: 1 su = 37.8 cm; this one
  +0.4%`). It does not read the file's unit, so it is the same check with one
  and without one, and it is the one that catches a bad measurement among good
  ones. Only measurements that state a distance and have a reading count
  toward it: a ruler implies no scale. A measurement with no reading gets the
  line with *this one has no reading*, and one that states no distance *this
  one states no distance*. The line is the same median that Scale to Median Measurement
  applies ([edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)),
  but it is computed here (`annotations::distance::scale_comparison`) rather than by
  core's `distance_measurement_scale`, because the edited mode draws it for a
  bench item, which is in no stored measurements, at the stated distance the
  item holds as an `f64` before a commit stores it as a `float32`, and because
  it is drawn for a measurement that has no reading of its own.

### The distance body

Two endpoint blocks, **A** and **B** (endpoint 0 and 1 of the format), then
the result block. The blocks are side by side where the panel is wide enough
for two (`BLOCK_MIN_WIDTH` each, a crop and a patch with the frame's margins,
232 points), and one above the other where it is not, as at the panel's width
in the default layout of a 1280 x 720 window. Every line of a block wraps
inside it, so neither block draws over the other.

Nothing in the panel is wider than the panel, in either mode, so it
normally scrolls only up and down. Each row that holds several pieces of
text, such as the header's first line and the edited mode's bench label and
node, wraps between them, and a single word longer than the line breaks. The
edited mode's two header fields take the width beside their names, up to 180
points (`HEADER_FIELD_WIDTH`) and down to 60 (`HEADER_FIELD_MIN_WIDTH`); a
block's image drop-down takes the block's width and cuts a long name short;
the `x` and `y` pixel fields, each with its letter, go one under the other
where the block is too narrow for both; and the crop shrinks to the block's
width where that is under 128 points. Whether the blocks sit side by side, how
wide each block is, and how wide the header fields are, is decided from the
panel's width read before anything in it is drawn, since egui widens a `Ui` to
take in a row that overflows it, and a width read after such a row would be
wider than the panel. The header fields are two rows, each name at the wider
name's measured width, rather than an `egui::Grid`, which lays out from the
column widths of the frame before: on the frame the panel narrows, as on
every frame of a splitter drag, a grid would still be at the old width.
Only in the edited mode and in a panel narrower than about 150 points, too
narrow for a header field at its minimum beside its name, is the content
wider than the panel; egui_dock's tab body, which scrolls both ways for every
panel, then scrolls it sideways. Each block shows:

- **The photograph's name** and the endpoint's pixel, `(412.3, 230.5)`.
- **The crop.** The photograph around the endpoint, 128 points square. Where
  the endpoint resolves, the crop is cut around the chosen candidate's square
  in that image, as Track View's crop is cut around a row's square
  (`patch_pictures::crop::patch_outline` and `region`), with the square's
  outline over it and a cross at the endpoint's pixel. The endpoint's pixel can
  be past that outline where it was extrapolated, and the crop is then widened to
  hold it (`Outline::reaches`). Where the endpoint does not resolve, the
  crop is a square of the photograph `UNRESOLVED_CROP_PX` (64) photograph
  pixels across, centred on the pixel, with the cross alone. The crop and
  its hover view are cut in one render from a photograph made of the
  photograph tiles both need (`state::read_peeked`, as Track View's crops
  are read), so nothing is decoded on the GUI thread and no whole pyramid is
  read ([photograph-cache.md](../core/camera/photograph-cache.md) § "In the
  viewer"). While those tiles are loading the cell says *loading…*; while
  the photograph is an out-of-core one waiting for its mipmap
  (`PeekedRead::Building`, `Crop::Building`), the cell draws a spinner with
  *Building mipmap…* under it (`patch_pictures::paint_building_mipmap`),
  which its hover text says too, asks for no photograph tile, and queues
  the photograph for *Build mipmaps*
  ([background-tasks.md](background-tasks.md) § "Build mipmaps"), the crop
  asked for again on every frame, so the frame after the run that makes the
  mipmap reads its tiles; the spinner asks for the frames it turns in, so
  the panel repaints every frame only while it draws one. Where the
  photograph cannot be read, the cell says *no crop* and why in its hover
  text, and the crop is cut again on every frame, so it is drawn once the
  photograph can be read.
- **The crop's hover view.** The photograph's full name, then the same crop in
  context, three times its width and height at 288 points
  (`marks::CONTEXT_FACTOR`, `CONTEXT_HOVER_SIDE`), with the outline and the
  cross, then bullets giving the pixel, the crop's size in photograph pixels and
  the patch's two axes in photograph pixels (`Patch: 41.2 px across, 39.8 px up`).
- **The patch.** The chosen point's patch bitmap (`PointView::patch_bitmap`),
  64 points square, with a cross at the endpoint's texel `(s, t)` (`s`
  across, `t` up, since a bitmap's rows step along `−v`), so the person sees
  which place on the surface the endpoint names. An endpoint extrapolated past
  the patch's border is off the bitmap, so the patch is drawn without a cross;
  one over a hole of a measured surface is on it and has its cross. The hover
  text of either says how far past the border or the surface's edge the endpoint
  is. For a file that stores
  bitmaps it is the point's stored one; for a file that stores none it is the
  display bitmap the open rendered into the same column
  (`PointSet::patch_bitmaps_for_display`). Absent where the endpoint does not
  resolve, where the reconstruction carries no bitmap column, or where the
  point's row is all zero, as Track View and the Track Table treat a row with
  no patch.
- **The resolution.** Where the endpoint resolves: the chosen point's ID with
  Track View's *Copy Point ID* button and its *Go to Point* button, which
  opens the Go to Point dialog holding that ID; the texel `(s, t)`, or for an
  endpoint no square holds and the resolver extrapolated
  ([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md#past-a-squares-border))
  `Place (s, t): (1.104, −0.300)` and `Extrapolated: 0.052 patch widths
  past the patch's border`, or `… past the edge of the patch's measured surface`
  where it is that surface which is continued; and the 3D
  position in the file's unit or in scene units, or, for a point at infinity,
  its direction and "This endpoint lies on a point at infinity, so no distance
  can be measured to it." Then "One patch holds the pixel." for a candidate
  that stood alone, or "Chosen from N patches", a disclosure listing every
  candidate in the resolver's order with its point, its cost and costliest
  term or why it was excluded, the chosen one marked. For an extrapolated
  endpoint it is "No patch holds the pixel; one is near enough." or "Nearest of
  N patches", a disclosure that also gives each candidate's distance past its
  border or its surface's edge. The texel a surface is continued from is not
  shown, since its number names nothing a person sees; `get_annotation` and the
  Python binding give it. Where the endpoint is
  refused: "No position:" and the refusal's sentence, which names the remedy.
  The panel says *patch* for what the resolver's specs call an observation's
  square, so that it uses one word for one thing.

The selected endpoint's block is filled with the visuals' selection colour and
outlined in the selection stroke.

The **result block** gives the result (§ "The readings"):

- With no stated distance: `Reconstructed: 11.94 cm` in the file's
  `world_space_unit`, or `Reconstructed: 0.3175 su`, whose hover text says
  what `su` means, where it declares none; no error and no implied scale.
- With a unit: `Reconstructed: 11.94 cm`, `Error: −0.0600 cm (−0.50%)`, whose
  hover text says the sign in words ("the reconstruction is 0.0600 cm shorter
  than the stated distance"), and `Implied scale: 1.0050×`.
- Without one: `Reconstructed: 0.3175 su` and `Implied scale: 1 su = 37.80 cm`.
- `No distance: endpoint B is not placed.`
- `No distance: endpoint B lies on a point at infinity.`
- `No distance: endpoint A has no 3D position.`, with the refusal's sentence
  in A's block above it.

These hold in both modes, for a stored measurement and for the focused item.
An endpoint that is not placed has no crop, patch or resolution: its block
says `Endpoint B is not placed.` and, in the read-only mode, "Tick Edit to put
the measurement on the bench, where the endpoint can be placed."
(`annotation_view::PLACE_ON_BENCH`); the edited mode's block is below
(§ "The edited mode").

### Endpoint gestures

These are Track View's row gestures ([track-view.md](track-view.md)), applied
to an endpoint, and they follow rules G1, G2 (a pixel of an image), G3, G5 and
G6 of [interaction-rules.md](interaction-rules.md).
The block's buttons keep their clicks; the name, the pixel, the crop and the
patch are one target. In the edited mode the name and the pixel are fields
(§ "Setting an endpoint by hand"), which keep their own clicks, and the
endpoint's letter beside the image drop-down takes their place in the target.

- **Click** (G1, G5): select the endpoint and its image, and reveal the
  endpoint's pixel in Image Detail (`Look::Reveal`).
- **Double-click** (G2): the click, then camera view through the endpoint's
  image turned toward its pixel, in one animated transition
  (`Viewer3D::look_through_toward_feature`), as a double-click on a Track View
  row does.
- **Hover** (G6): an endpoint block sets the hovered image to the endpoint's, which brightens its
  frustum and outlines its thumbnail, and clears the hovered point.
- **Right-click** (G3): on a stored measurement it opens no menu; in the
  edited mode it opens the block's menu, *Switch Image…*
  (§ "Switching an endpoint's image").

In the edited mode a click on a block selects the endpoint and its image with a
reveal of the item's pixel (`AppState::click_item_vertex`), and a
double-click enters camera view toward it, as for a stored row.

## The edge

[annotation_view/edge.rs](../../crates/sfm-explorer/src/annotation_view/edge.rs)
draws an edge, stored or on the bench. An edge states no quantity, so it has no
result and no median line. Of each vertex the panel shows what the file stores
and the 3D position read from it under its side flags
([measurement-endpoint.md § "An edge's vertex"](../core/reconstruction/measurement-endpoint.md#an-edges-vertex)),
with core's default options.

**A stored edge** is read-only:

- **The header**: the kind and index (`Edge #2`) and the reconstruction's
  label, then the edge's own label, or *No label* for one that is empty or
  only white space.
- **The count line**: `3 vertices in 2 images`, as the Scene tree's row has it
  (`annotations::edge::count_text`).
- **One row per vertex**, in the edge's order, a block like an endpoint's. Its first
  three lines are its index and
  its image's name (`Vertex 0  IMG_0004.jpg`); its pixel and its tangent
  (`(412.3, 230.5)  tangent (0.600, 0.800)`), the edge's unit direction there
  pointing the way the vertex index increases; and on which sides of the edge
  there is a surface, in words (`surface on the left`, `surface on the right`,
  `surface on the left and right`; `annotations::edge::sides_words`). Under them
  is what the vertex reads (`annotations::edge::reading::reading_lines`):
  - its position in the file's unit (`Position: (0.2200, 0.000, 0.000) m`), or its
    direction for one at infinity;
  - the point whose patch that is on, and how far past the patch's edge where it was
    extrapolated (`From pt3d_1a2b_17, 0.052 patch widths past the patch's border`),
    with the side where both are flagged (`From pt3d_1a2b_17 on the right`);
  - with both sides flagged, what the other side has: how far its position is from
    the vertex's and its point (`Left: 1.01 m away, pt3d_1a2b_4`), `Left: at
    infinity, …`, or why it has none (`Left: no patch reaches the pixel`).

  A vertex with no position says so in the warning colour, in a few words (`No
  position: no patch on the left reaches the pixel`), and under it which point
  would give a position without the flags (`Without the flags: a position from
  pt3d_1a2b_9, on the right`).

  Between the first three lines and the reading are the two pictures of an
  endpoint block (§ "The distance body"), side by side: the photograph around the
  pixel, with the vertex's mark, the arrow along its tangent and the short lines
  on its flagged sides as Image Detail draws them, and the patch the position is
  on with the place marked. In a panel too narrow for both at the endpoint
  block's size the crop is made smaller, so that the two stay side by side. The
  code of both pictures and of their caches is the endpoint block's.
  The hover text gives the whole name, the pixel and the tangent unrounded, the
  whole sentence of a refusal, and two lines for each side: its position (`Left:
  (0.2200, 0.0000, 0.0000) m`), and its patch (`From pt3d_1a2b_17, which holds the
  pixel`).

  The readings are taken on the GUI thread the first time a version, or an item's
  value, is asked for, and kept on the node
  (`SceneNode::edge_readings`, `SceneNode::edge_item_readings`). The wire shares
  them, but for `get_annotation` with `item`, which reads the item's vertices
  itself, as it does a distance item's endpoints.

**An edge item**, with the **Edit** box ticked, has the same count line and one
block per vertex, read from the item and edited in place (§ "Setting a vertex by
hand"), under:

- **The toolbar**, a measurement item's: **Auto-Commit**, the one setting for
  both kinds; *Commit*, which writes the item into the reconstruction
  (`AppState::commit_bench_annotation`), is greyed with the sentence the
  commit would refuse with (`AppState::annotation_commit_refusal`), and is
  shown while Auto-Commit is ticked only where the item holds what its row
  does not (`AppState::annotation_uncommitted`); *Discard*, which takes the
  item off the bench; and *Rename*, which opens a field in place for the
  item's label **on the bench**, as a measurement item's does, and not for the
  edge's own label. *Discard* and *Rename* are greyed only while a background
  task holds the node. Under it, while Auto-Commit is ticked, the item holds
  what its row does not and its commit is refused, is the line saying why
  (§ "Auto-Commit", "An edge of one vertex"). An open *Rename* field, an edge's or a
  measurement's, belongs to the item it was opened on: it closes when that item
  is no longer the focused one, or is renamed elsewhere, as over MCP, and a step
  on the item or its commit leaves it open.
- **The header**: the item's label on the bench and its node; `From Edge #2:
  Commit replaces it`, or `From no stored row: Commit adds it as a new row`
  where its origin resolves to none; and the edge's own label in a **Label**
  field. The field is a measurement's label field: Enter or a click elsewhere
  makes the label step (`AppState::set_bench_annotation_label`), Escape puts back
  what the item holds, a field left with the text it had makes no step, and an
  empty label is refused in one failed row. It is greyed while a background
  task holds the node and on a view-only bench. Text being typed belongs to the
  item it was typed for, and is dropped when another item is focused, also one
  with the same label on another node's bench.

The vertices are also changed in Image Detail (§ "Drawing edges", "The focused
item's handles") and by the step tools over MCP
([mcp-server.md](mcp-server.md#the-edge-items-step-tools)), and a step made
either way is on the panel's next frame.

**A vertex row's gestures** are an endpoint block's (§ "Endpoint gestures"),
under the same rules. The whole row is the target, but for its controls, which do
their own thing and select nothing.

- **Click** (G1, G5): select the vertex and its image, and reveal its pixel in Image
  Detail, on a row of a stored edge (`AppState::click_vertex`) and of the item
  (`AppState::click_item_vertex`). The selected vertex's row is drawn with the selection's fill
  and outline, as a selected endpoint's block is, and a Ctrl-click on that row
  deselects the vertex alone ([bench.md](bench.md) § "The selected vertex"). A vertex
  selected in Image Detail does not scroll its row into view.
- **Double-click** (G2): the click, then camera view through the image, turned
  toward the pixel (`Viewer3D::look_through_toward_feature`).
- **Hover** (G6): the row sets the hovered image and is drawn with the hover
  fill.
- **Right-click** (G3): on a row of the item, its menu, *Switch Image…* (§
  "Switching a vertex's image") and *Sides to All Vertices* (§ "The side controls").
  A stored edge's row has none.

A vertex whose image index is past the image set, which only a value built by
hand holds, is drawn as `image #99` and takes no gesture.

**The rows' cost.** A row is as high as what is in it, its pictures, its controls
and the lines of its reading, so the space between any two rows is the same. Only
the rows the panel shows are laid out, drawn and tested against the pointer,
however many vertices the edge has, and only their pictures are asked for; a frame
counts the lines of the others from their cached readings. The one exception is a
row with a field being typed in, which is laid out wherever it is so that the text
is not lost. The rows are placed by
hand inside the panel's one vertical scroll area rather than with
`ScrollArea::show_rows`, since the header scrolls with them. That needs the
height of a row before it is drawn (`annotation_view/edge/block.rs`,
`BlockLayout`), which is why a name too long for the panel
is shortened with an ellipsis rather than wrapped, and why the two pixel fields,
and the two checkboxes, go on one line or on two by a width worked out in
advance. The edge's own label is
kept to one line in the same way, a line break in it drawn as a space.

### Setting a vertex by hand

[annotation_view/edge/block.rs](../../crates/sfm-explorer/src/annotation_view/edge/block.rs)
draws the controls of a vertex of an edge item. Each acts on the vertex of its own
row, whether or not that vertex is the selected one, and selects nothing. Each
change is one step through `AppState::edit_edge`: one version, committed with it
while Auto-Commit is ticked, and one failed `Bench` row where it is refused.

- **The image**, a drop-down of the reconstruction's images named `vertex 3 image`
  in the widget listing, and **the pixel**, two number fields `vertex 3 pixel x` and
  `vertex 3 pixel y`. They are an endpoint block's own (§ "Setting an endpoint by
  hand"; [annotation_view/vertex_fields.rs](../../crates/sfm-explorer/src/annotation_view/vertex_fields.rs)),
  with the same drafts, Enter, Escape and loss of focus. What is typed is for the
  vertex the row had then: where the row gets another vertex or that coordinate changes
  before it is committed, as when an agent removes a vertex before it, the field takes
  the new value and commits nothing. The row has another vertex where its image
  changed, where its pixel and its tangent both did, or where either did and the number
  of vertices too. A coordinate is the step
  `MoveVertex`, `Moved vertex 3 of edge #2 to A.jpg (412.0, 230.5)`, which keeps the
  tangent and the flags. Text that is not a number is refused as an endpoint's is:
  *Cannot move vertex 3 of edge #2: "abc" is not a number.*
- **Picking another image** is the step `SetVertexImage`, with the same label. It
  keeps the numbers of the pixel, as an endpoint's drop-down does, and the flags. The
  tangent is a direction in the axes of one photograph, so it cannot be kept in the
  same way: it becomes the edge's direction on the surface, as the new image shows
  that direction at the pixel. Where there is no such direction, because the vertex
  has no position or the edge runs toward the new camera there, the numbers of the
  tangent are kept as those of the pixel are, for the person to turn the arrow in
  Image Detail
  ([core/bench/editable-annotation.md](../core/bench/editable-annotation.md) § "The
  steps on the vertices").
- **Switch image…** moves the vertex to the same place in another photograph (§
  "Switching a vertex's image").
- **Surface on left** and **Surface on right**, two checkboxes that show and set the
  vertex's two flags, named `vertex 3 surface on left` and `vertex 3 surface on
  right`, by the rule of § "The side controls".

All are greyed while a step on the item would be refused
(`AppState::bench_edit_refusal`), with that sentence as their hover text. A stored
edge's rows have none of them.

### Switching a vertex's image

A vertex of an edge item is moved to another photograph as an endpoint is (§
"Switching an endpoint's image"): *Switch image…* on its block and *Switch Image…* in
the block's right-click menu open the same popup, drawn by the same code with the
same rows, readings, marks and ways of closing it
(`AnnotationView::show_switch_popup`). What differs follows from a vertex having side
flags and a direction:

- **The offers** are core's `edge_vertex_views`
  ([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)
  § "The photographs a person can choose from"): the other photographs that show the
  place the vertex is at on the surface, found from the patches on its flagged sides,
  the point the vertex reads first (`Point pt3d_9f2c41d0_812: the point the vertex
  reads`).
- **The mark** is judged under the vertex's flags: it is there where the vertex would
  read another point, or none, on the flagged sides.
- **A row with no direction.** A vertex needs the edge's direction in its photograph.
  Where that cannot be worked out, as where the edge runs toward the camera, the row
  is marked `⚠ no direction there`, its hover text says why, and a click on it does
  nothing.
- **The step** is `EdgeStep::SwitchVertex`: the vertex's image, pixel and tangent at
  once, its tangent being the edge's direction in the new photograph worked out from
  the surface, as it is for a vertex whose image is dropped. The flags are kept, but
  exchanged in a photograph that shows the surface mirrored. It is one version,
  labelled `Moved vertex 3 of edge #2 from A.jpg to B.jpg`, undone, committed under
  Auto-Commit and drawn live as every step on the item is.

The button and the entry are greyed, with the reason as hover text
(`annotation_view::vertex_switch_refusal`), while a step on the item would be refused
and where the vertex has no position: *Vertex 3 has no position, so no other image can
be offered:* and the reading's refusal.

## The Edit box

Track View's **Edit** box, with the same meaning: it is ticked exactly when the
focused item is an annotation, of either kind, on the selected node's bench
(`AppState::focused_distance_label`, `AppState::focused_edge_label`).
Track View and Annotation View each tick their box only for their own kinds of
item, so with an annotation focused Track View's box is clear,
and the reverse.

- **Ticking it with an annotation selected** puts that one on
  the bench and focuses it (`AppState::set_annotation_editing`,
  which calls `put_annotation_on_bench`): one
  version, `Put distance #2 on the bench` or `Put edge #2 on the bench`, the
  item labelled by its kind and row. Where an item on the
  bench already came from that row (its origin, followed to the cursor), that
  item is focused instead and no version is pushed. Only the put is refused
  while a background task holds the node, and the box is greyed with the
  node's sentence then.
- **Ticking it with none selected** focuses the most recently focused
  annotation item, of either kind, still on a bench
  (`AppState::most_recent_annotation_item`), and with
  none of those the box is greyed, naming the gestures that put one on the
  bench.
- **Clearing it** unfocuses the item, which stays on the bench; the selected
  annotation is left as it is.
- **While a new edge is started** that has no vertex yet, the box is ticked though no
  item is focused, since the panel shows what is being made and not a stored
  annotation. Clearing it gives the new edge up (§ "Adding vertices", "Turning it
  off").

The selected vertex stays selected through a tick and a clearing, an edge's where
the stored row and the item hold the same vertices ([bench.md](bench.md) § "The selected
vertex").

A double-click on an Annotations row and *Edit on Bench* in
its menu do what a tick does, and raise the panel. On a `sift_files` reconstruction the
measurement goes on the bench and is viewed as on any other, and its commit is
refused with the view-only sentence, ending *then commit the annotation
again.* ([bench.md](bench.md) § "A view-only bench").

**While an annotation item is focused**, the selected annotation is its origin
followed to the cursor, or none where its row is gone or the person cleared the
selection, and the selected point is left alone: selecting a point on the same
node keeps the item focused, and
selecting any other annotation, or anything on
another node, unfocuses it
([bench.md](bench.md) § "The focused item").

## The edited mode

With the box ticked and a measurement item focused the panel shows the item
(an annotation item's is § "The edge"):

- **The toolbar**: the **Auto-Commit** checkbox (§ "Auto-Commit"); *Commit*
  (§ "The commit"), greyed with the refusal the step would give, and, while
  Auto-Commit is ticked, shown only where the item holds what its stored row
  does not; *Discard*, which takes the item off the bench in one version;
  and *Rename*, which opens a field in place and commits on Enter or *Set*, as
  Track View's do. *Discard* and *Rename* are greyed only while a background
  task holds the node. While Auto-Commit is ticked and the item holds what its
  row does not because its commit is refused, a line under the toolbar says
  so in the error colour: `Not committed: Apply or cancel the camera model
  proposal first.`
- **The header**: the item's label on the bench and its node; where it came
  from, `From Distance #2: Commit replaces it`, or `From no stored row: Commit
  adds it as a new row` where its origin resolves to none; the measurement's
  own label and its stated distance, each in a field (§ "The label and the
  stated distance"); and the median line (§ "Live readings").
- **The endpoint blocks**, as for a stored measurement, read from the item's
  endpoints, with the image name as a drop-down of the reconstruction's images
  and the pixel as two number fields (§ "Setting an endpoint by hand"), then
  *Switch image…* under the pixel, and a right-click menu holding *Switch
  Image…* (§ "Switching an endpoint's image"). The 3D position stays
  read-only, in the resolution, since it follows from the image and the pixel.
  An endpoint that is not placed, which a new measurement's endpoint B is and
  deleting the image an endpoint was in leaves, is a block saying `Endpoint B
  is not placed.` and how to place it, "Right-click a pixel in Image Detail, or
  a point in the 3D view, and choose Set Endpoint B Here."
  (`annotation_view::place_instruction`), with its *Switch image…* greyed.
- **The result block**, from the live readings, as for a stored measurement:
  the reconstructed distance alone where no stated distance is given, and
  `No distance: endpoint B is not placed.` where an endpoint is missing.

### The label and the stated distance

The header shows the measurement's own label and its stated distance as two
fields, **Label** and **Stated distance**, the second holding the number and
the unit in one, `153 cm`. An empty field shows *No label* or *No stated
distance* in grey. A field commits on Enter or when it loses focus, with text
other than what it held when it took focus, and Escape puts it back and
commits nothing, as Track View's *Rename* field reads Enter
([track-view.md](track-view.md)). A field reads whether it has the keyboard
focus from egui's memory, which is what the text input takes typing by, and
not from `Response::has_focus`, which is also false while the window is not
the operating system's front window, so typing that reaches a field, such as
an agent's `type_text` into a viewer behind another window, is committed. The
panel reports the text and the dock makes the step, so a refusal is a failed
Action Log row in the step's words.

Each commit is one bench step on the focused item, made by a pure core function
from one `EditableMeasurement` to the next
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md) §
"The label and the stated distance"), which replaces the item's `Arc` under
the same `ItemId`: one version through `History::push_bench`, listed in the
Edit History and undone by `Ctrl+Z`, with one `Bench` row. With Auto-Commit
clear, neither changes the reconstruction or marks the node dirty, and the
stored row changes only when the item is committed; with it ticked, the item
is committed in the same version (§ "Auto-Commit").

| Step | Label in the Edit History |
|---|---|
| Set the measurement's label (`AppState::set_bench_annotation_label`) | `Set the label of distance #2 to "paw width"` |
| Set the stated distance (`AppState::set_bench_stated_distance`) | `Set the stated distance of distance #2 to 4.2 cm` |

- **The label** follows the file's rule
  ([sfmr-file-format.md § Labels](../formats/sfmr-file-format.md#labels)). One
  that is empty or only white space, has more than 512 characters, or holds a
  control character or a line break is refused with core's sentence, in a
  failed row of the Action Log, and the item keeps the label it had: *Cannot
  set the label of distance #2: a label has at most 512 characters, and this
  one has 600.* A newline or a carriage return in pasted text becomes a space
  as it enters the field, so the person sees it before committing; nothing else
  pasted is changed or cut. The label is kept as typed and is not the item's
  name on the bench, which *Rename* sets.
- **The stated distance** is read by core's `parse_stated_distance`: a number
  with an optional unit suffix, `12in`, `30.48cm` or `30.48 cm`. A bare number is in
  the reconstruction's `world_space_unit`, or in metres where it has none, and
  the field's hover text names that unit. Text that does not read, a suffix
  other than `mm`, `cm`, `m`, `in` and `ft`, and a value that is not finite and
  strictly positive as the file's `float32` are refused with core's sentence:
  *Cannot set the stated distance of distance #2: the stated distance is -2,
  which must be finite and strictly positive.*
- **A value the item holds already**, the same label or the same distance and
  unit as the file would store them, pushes no version and writes the no-effect
  row (`Set the label of distance #2 to "paw width": no effect, it has that
  label already`).
- **Both are refused** while a background task holds the node and on a
  view-only bench, with the shared sentence (`AppState::bench_edit_refusal`),
  which on a view-only bench ends *then edit the annotation again.*
  The fields are then greyed, with that sentence as their hover text.

### Switching an endpoint's image

An endpoint sits on one texel `(s, t)` of a point's patch, and every other
observation of that point holds the same texel at a pixel of its own image,
in its own square. So the endpoint can move to any of those photographs
without moving on the surface, and a person picks the one that shows the
endpoint best. Core's `endpoint_views` finds them
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)
§ "The views of an endpoint"): for each candidate the resolver finds at the
endpoint's image and pixel, chosen or not, every other observation of its
point, at the pixel where that observation's square holds the candidate's
texel, dropped where that pixel is outside its image or the square faces away
from that camera, and, on a measured surface, where the observation does not
show the texel, or another part of the surface hides it. A place a measured
surface is continued to is offered where the other observation's surface
continues to the same place.

**The button and the menu.** Each endpoint block of the edited mode has
*Switch image…*, and a right-click on the block (G3)
opens a menu with *Switch Image…*; both open the popup, anchored on the
button. Both are greyed, with the refusal as their hover text
(`annotation_view::switch_refusal`), while a step on the item would be
refused (a background task holding the node, or a view-only bench, in
`AppState::bench_edit_refusal`'s sentence), where the endpoint is not placed
(*Endpoint B is not placed, so it has no image to switch from.*), and where
the resolver refuses it (*Endpoint B has no position, so no other image can be
offered:* and the resolver's sentence), since then no square names a place for
another photograph to show.

**The popup** opens with a sentence that says what its rows are
(`annotation_view::switch_introduction`): *Each row is the same place on the
surface, seen in another photograph. Click one to move the endpoint there.*,
with *the same place, past the patch's border,* or *the same place, past the
edge of the patch's measured surface,* for an extrapolated endpoint. It lists
the offers, read when it opens and again after a step on
the item or an edit of the reconstruction. They are grouped by point, the
chosen candidate's point first (`Point pt3d_9f2c41d0_812: the point the
endpoint resolves to`), then the others' in the resolver's order (`another
patch holding the pixel`, or for an extrapolated endpoint `another patch near
the pixel`). An extrapolated endpoint's rows are the same place past the borders
of the other observations' squares. Each row is drawn as an endpoint block draws its
pictures:

- a crop of that photograph, 96 points square, cut around that observation's
  square as Track View cuts a row's crop, with the square's outline and a
  cross at the offered pixel, and the endpoint crop's hover view;
- the image name and the offered pixel;
- the observation's `ℓ`, in the file's unit, in `su` without one, or in
  degrees for a point at infinity (`ℓ not read` where it has no stored
  reading), and its viewing angle `θ`: the readings the resolver's cost reads,
  so the sharper and less oblique views stand out;
- a warning mark where the endpoint would resolve elsewhere there, because
  another square holds the offered pixel in that photograph, or ends nearer it,
  and wins (`⚠
  resolves to point pt3d_9f2c41d0_915 there`), or where it would have no
  position there (`⚠ no position there`).

A click on a row's crop, name, pixel, readings or mark is the step, and closes
the popup; a click outside closes it with no step. The panel reports the row
and the dock makes the step, so a refusal is a failed Action Log row in the
step's words.

**The step** (`AppState::set_bench_distance_endpoint` with
`EndpointMove::Switch`) is made by core's `set_measurement_endpoint`
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md) §
"Setting an endpoint"): one version through `History::push_bench`, which
replaces the item's `Arc` under the same `ItemId`, listed in the Edit History
and undone by `Ctrl+Z`, with one `Bench` row, leaving the reconstruction alone
and the node clean while Auto-Commit is clear, and committing the item in the
same version while it is ticked (§ "Auto-Commit"). It sets the image and the
pixel only; the point and the
texel the endpoint resolves to there are the row's, unless the row is marked.

| Step | Label in the Edit History |
|---|---|
| Switch an endpoint's image (a popup row) | `Moved endpoint A of distance #2 from IMG_0004.jpg to IMG_0011.jpg` |
| Set an endpoint's image and pixel (the block's fields, *Set Endpoint A Here* and *Set Endpoint B Here*, and the wire's `set_bench_distance_endpoint`; § "Setting an endpoint by hand") | `Moved endpoint A of distance #2 to IMG_0004.jpg (412.3, 230.5)` |
| The same, for an endpoint not placed | `Set endpoint B of distance #2 to IMG_0050.jpg (88.0, 301.5)` |

An endpoint at that image and pixel already, as the file would store the
pixel, pushes no version and writes the no-effect row. The step is refused
while a background task holds the node, on a view-only bench, for a switch of
an endpoint not placed, and for an image past the image set or a pixel outside
`[0, width) × [0, height)` of its image, in the commit's sentence (*Cannot
move endpoint A of distance #2: endpoint A's pixel (640, 3) is outside image
0, which is [0, 640) x [0, 480).*).

### Setting an endpoint by hand

The image and the pixel are the endpoint; everything else a block shows is
derived from them. So both can be set directly, in three places, each the step
of § "Switching an endpoint's image" with `EndpointMove::Set` on the focused
item, which the wire's `set_bench_distance_endpoint` also makes: one
version, labelled by the pixel, with a refusal written as one failed `Bench`
row in the step's words. None of them sets the 3D position, the point or the
texel: they follow from the image and the pixel through the resolver every
time, and a setting that disagreed with them could not be kept.

**In the endpoint block.** In the edited mode the block's first line is the
endpoint's letter beside a drop-down of the reconstruction's images, named
`endpoint A image` in the widget listing, and the next is the pixel as two
number fields, `x` and `y` (`endpoint A pixel x`, `endpoint A pixel y`). A
field shows its coordinate as the shortest text that reads back as the same
`float32`, which is how the file stores it (`148.00723`), so a field left as it
is commits nothing. Each field is wide enough for that text: for eleven
characters of digits and a decimal point, which hold any such coordinate from
0.1 up to 100,000 pixels (`117.847664`, `0.123456789`), or for the text it
holds where that is wider, as a smaller coordinate's leading zeros can make it
(`vertex_fields::pixel_field_width`).

- **Picking another image** in the drop-down is one step that sets that image
  and the pixel the endpoint holds; picking the image it holds asks for
  nothing.
- **A pixel field** commits as the header's fields do (§ "The label and the
  stated distance"): on Enter or when it loses focus, with text other than what
  it held when it took focus, and Escape puts it back and commits nothing. Each
  field keeps its own draft, so moving straight from `x` to `y` commits the `x`
  once. A commit is one step that sets the image the endpoint holds and the
  pixel with the coordinate typed.
- **Text that is not a finite number** asks for no step and writes one failed
  row: *Cannot move endpoint A of distance #2: "abc" is not a number.* A pixel
  outside the image is refused by the step, in the format's sentence above,
  whether a field or the drop-down named it.
- The drop-down and the fields are **greyed** while a step on the item would be
  refused (`AppState::bench_edit_refusal`: a task holding the node, or a
  view-only bench), with that sentence as their hover text.

An endpoint that is not placed has no fields, since it has no image or pixel to
start from; the menus below place it.

**In Image Detail.** With a measurement item focused, Image Detail's context
menu gains `Set Endpoint A Here` and `Set Endpoint B Here` after its bench
entries, which set that endpoint of the focused item to the image shown and the
pixel the menu was opened at
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Image Detail:
the context menu"). The context menu is the viewer's way to name a pixel, so
this is where a person zoomed in on a photograph places an endpoint precisely.
Any pixel of the photograph is taken; the endpoint does not have to resolve,
since the pixel is what the file stores.

**In the 3D view.** With a measurement item focused, the menu a right-click
opens on a point (G3) offers the same two entries after the point's own, which
set the endpoint to the pixel that shows the **spot right-clicked** on the point's
patch, or to the point's reference pixel where the right-click was not on its
drawn patch (§ "The spot under the pointer")
([viewport-navigation.md](viewport-navigation.md) § "The point context menu").
Choosing one selects the point and then sets the endpoint
(`AppState::apply_point_gesture`); the point is on the item's node, so the
item stays focused.

The entries of both menus are offered only while a measurement item is
focused, and either menu places an endpoint that is not placed (`Set endpoint B
of distance #2 to ...`). They are greyed with the reason as hover text
(`EndpointTarget::refusal_on`) while a step on the item would be refused, and
on a node other than the item's, naming the item's node (*The measurement
being edited, distance #2, is on dino, so its endpoints are set from that
reconstruction's images and points.*). Image Detail shows a photograph of the
selected node, which is the item's node while the item is focused
([bench.md](bench.md) § "The focused item"), so only the 3D view's menu meets
this last case, when it is opened on a point of another node.

#### The spot under the pointer

A point in the 3D view is not a pixel, and a measurement's endpoint must be
one. The pixel is taken in the image of the point's **reference observation**
(`tracks/reference_observations`), the observation its bitmap on screen was
rendered from. The reference is the one the point holds in the version on
screen, a pick only the display render made included.

**The spot.** The viewport reads where the right-click landed on the point's
drawn patch (`Viewer3D::texel_under_pointer`): its pick ray, through the
click's place with the camera of the frame the click landed on, taken back
through the node's display transform as the bench handles' readings are, is met
with the plane of the point's patch frame (`annotations::distance::texel_under_ray`).
The ray is kept from the click's frame because the point is known only once
the pick at the click's pixel is read back, a frame or more later
([viewport-navigation.md](viewport-navigation.md) § "The point context
menu"). The surfel is drawn at the HUD's patch size,
`2^patch_size_log2` times the stored patch, with its bitmap stretched over it,
so the hit is divided by that scale: the texel `(s, t)` is the one the bitmap
shows under the pointer, in the units the resolver and `OrientedPatch` use,
each in `[-1, 1]`. Where the node's style is Patches and the point is drawn
as its measured surface (the upload's `marched_codes`: a finite point whose
surface is measured, with every texel whose bitmap alpha is `0` left out),
the ray is met with that surface drawn at the same scale instead, from above
only, by core's `OrientedPatch::meet_surface`, the march the shader draws it
with; a ray through a hole in it meets no texel. The menu records the texel with the point
(`annotations::distance::PointSpot`) on the frame it opens, as Image Detail records its
`context_menu_pixel`, because the entries are chosen on later frames, after
the pointer has moved. An entry then maps the texel into the reference
image (`annotations::distance::spot_pixel`): the pixel where the reference
observation's square, the patch slid onto its keypoint and seen through that
image's own intrinsics, holds the texel, on a measured point at its height
on the surface, core's `texel_pixel`, the mapping
`endpoint_views` offers its views through. The endpoint resolves back to the
same point at that texel, unless another square in that image holds the pixel
and wins the ranking.

**The reference pixel** is what the entries take where there is no spot: the
image of the reference observation and its keypoint
(`annotations::distance::reference_pixel`). The keypoint is where the reference
observation's square is centred, so the endpoint resolves to texel `(0, 0)` of
the point's own patch, which is the point itself. The entries fall back to it
where:

- the pointer is not on the point's drawn square: the node draws its points as
  dots (its style is Dots, it has no patch bitmaps to draw surfels with, its
  points are hidden, or the patch opacity is 0), the point itself is drawn as
  a dot because its own patch frame or bitmap row is empty (written where the
  reference rule picks no observation), or the click landed on the point's dot
  outside the square;
- in the Patches style, the ray meets the point's drawn surface nowhere from
  above, as the shader draws it; the two bars below are not applied there,
  since the shader also draws a steep rise seen from below the patch's plane
  or at a grazing angle to it;
- on a flat square, the ray sees the square's back, which the viewport
  culls, or meets its plane at under 5° (the bench's `MIN_PLANE_ANGLE_DEG`):
  a pixel of pointer travel then crosses more than eleven pixels' worth of
  the square, so the texel under the pointer is not the one aimed at, the
  reason the bench's plane handles refuse a press under the same angle;
- the texel's place falls outside the reference image, or the square faces
  away from that image's camera, or, on a measured point, the reference
  observation does not show the texel
  ([../core/reconstruction/measurement-endpoint.md § The views of an endpoint](../core/reconstruction/measurement-endpoint.md#the-views-of-an-endpoint)).

The 3D view's entries are greyed, with hover text saying why, where the point
has no reference pixel, asked in this order:

- it has no patch frame (a `sift_files` reconstruction, or a point the patch
  pass left without one): "This point has no patch, so no pixel stands for it.";
- it has no reference observation (`-1`, or no column): "This point has no
  reference observation to take a pixel from.";
- it is a point at infinity: "This point is at infinity, so no distance can be
  measured to it."

The entries do not check that the pixel resolves back to the same point: a
neighbouring square can hold the same pixel and win the ranking. The endpoint
block then shows which point it resolved to, as for any endpoint.

### Live readings

The focused item's readings are computed from the item, not read from the
stored row: each placed endpoint is resolved against the version at the cursor
with the resolver's default options (`annotations::distance::item_reading`, which calls
core's `resolve_distance_endpoints`), and the result block and the median line
are computed from those. The node keeps them against the item's `Arc` and the
version's document serial (`SceneNode::item_reading`, beside
`SceneNode::measurement_readings`), so a step on the item, or an edit of the
reconstruction under it, reads them again on the next frame, and the panel and
every view drawing the focused item (§ "Drawing measurements") read one
resolution between them. The median line
compares the item with the stored measurements other than its origin, so a
person sees whether a change brings it into line before committing it.

### The commit

*Commit* writes the focused item into the reconstruction
(`AppState::commit_bench_annotation`, [bench.md](bench.md) § "Measurement
items"): the row its origin names at the cursor is replaced, or, where it names
none, a row is appended. It is one ordinary edit, as a track's commit is
([edits/commit-track.md](edits/commit-track.md)): one version, one Action Log
row of kind `Edit` (`Committed distance #2 in dino`, `Added distance #4 in
dino`), undoable like any other, and the node is marked dirty. The new value
shares the old one's base, so no point, track or patch bitmap is copied and no
point index moves. The item stays on the bench and focused, its origin
re-seated on the row written, which is selected. A commit onto a row that
already holds exactly what the item holds pushes no version and writes a
no-effect row, and still selects the row.

The button is greyed with the refusal as its hover text, asked of the item it
would commit (`AppState::annotation_commit_refusal`), so the button and the
step cannot disagree: a background task or a camera model proposal holding the
node, a view-only bench, and core's refusals, a label the file does not store,
a placed endpoint's image past the image set or its pixel outside its image
([core/bench/editable-measurement.md](../core/bench/editable-measurement.md) §
"The commit"). An endpoint not placed and no stated distance do not stop a
commit, since the file stores them as absent, and an endpoint the resolver
refuses does not either, since the pixel is what the file stores.

### Auto-Commit

A person who changes a measurement wants the file to hold the change, and a
separate *Commit* after each step is a click that adds no information. So the
toolbar's **Auto-Commit** checkbox, ticked at launch, commits the item with
each step on it. It is one setting for the viewer, for measurement items and
annotation items alike, and what this section says of a measurement item holds
for an annotation item but where it says otherwise. It is
`AppState::annotation_auto_commit`, kept for the session only and saved
nowhere, as the other
panels' checkboxes are (Image Detail's and the 3D view's *Show all
measurements*, the Action Log's *Detailed timing*, Track View's *Lock*), and
held on `AppState` rather than in the panel because the wire's steps follow
it too (§ "MCP"). Changing it writes one `Display` row, `Auto-Commit on` or
`Auto-Commit off`, and is no step: it pushes no version.

**The steps it commits** are every step that changes what the item would
store: setting the label and the stated distance (the header's fields);
setting an endpoint's image and pixel (the block's drop-down and pixel fields,
*Set Endpoint A Here* and *Set Endpoint B Here* in Image Detail's menu and the
3D view's point menu, and a handle drag in Image Detail); *Switch image…*;
and starting a measurement with *New Measurement from Here*, whose commit
appends the new row at once (§ "Creating a measurement"). On an annotation
item they are the label field and the steps of
[bench.md](bench.md#annotation-items) § "Annotation items", a new edge's start
included. Each goes through
the one call that pushes an annotation item's version
(`AppState::push_annotation_version`), so
the gestures and the wire's tools (`set_bench_annotation_label`,
`set_bench_stated_distance`, `set_bench_distance_endpoint`,
`create_bench_distance`, and for an edge its step tools and
`create_bench_edge`) cannot differ. *Rename*, *Discard*, putting a
stored row on the bench and focusing an item change nothing the row holds,
and are not followed by a commit. Nor is *Duplicate*: the copy has no origin,
so its commit would store the same measurement or edge twice. Track items have no
Auto-Commit.

**A step and its commit are one version.** The item as the step leaves it is
committed by core's `commit_measurement` or `commit_annotation`, as *Commit*
commits it, and the
step's bench and the commit's value are pushed together through
`History::push_pair`, the version *Commit* itself pushes. A person made one
change, so one `Ctrl+Z` takes back both the step on the bench and the row,
and a redo puts back both. The version has one
`Edit` row and the node is marked dirty. Its label is the step's followed by
the commit's:

| Step, with Auto-Commit ticked | Label in the Edit History and the Action Log |
|---|---|
| Set the label | `Set the label of distance #2 to "paw width" and committed distance #2 in dino` |
| Set the stated distance | `Set the stated distance of distance #2 to 4.2 cm and committed distance #2 in dino` |
| Set an endpoint | `Moved endpoint A of distance #2 to IMG_0004.jpg (412.3, 230.5) and committed distance #2 in dino` |
| Switch an endpoint's image | `Moved endpoint A of distance #2 from IMG_0004.jpg to IMG_0011.jpg and committed distance #2 in dino` |
| Start a measurement | `Put distance from IMG_0042@142,198 on the bench and added distance #5 in dino` |
| Any step on an item whose row was deleted | `Set the stated distance of distance #2 to 4.2 cm and added distance #4 in dino` |
| Reverse an edge | `Reversed edge #2 and committed edge #2 in dino` |
| Add a new edge's second vertex | `Added vertex 1 of edge from IMG_0042@142,198 at IMG_0042.jpg (171.0, 214.5) and added edge #3 in dino` |

The item's origin is re-seated on the row written, at the version the commit
was computed from, and the row is selected, as after *Commit*. A step that
pushes no version (the no-effect row) commits nothing. A step that brings the
item back to exactly what its row holds is pushed alone, as a bench version,
since the commit would write nothing.

**A refused commit leaves the step on the bench.** Busy and view-only nodes
refuse the step itself, and core's refusals do not follow an allowed step on
a measurement item put on from a stored row or started in the viewer: the label
step refuses a label the file does not store, the endpoint steps and the start
refuse an image past the image set and a pixel outside the image, and a row
read from a file holds neither, since the format refuses both. What is left is
a camera model proposal open on the node, which refuses a commit but no bench
step. Then the step is pushed alone, a bench version with its `Bench` row, and
the panel shows *Commit* greyed with the refusal and the line under the
toolbar, `Not committed: Apply or cancel the camera model proposal first.` Once
the proposal is applied or cancelled the line goes and *Commit* is enabled; a
click on it, or the next step, commits the item.

**An edge of one vertex** is the other refusal, since a stored edge has at
least two. A new edge has one vertex until a step adds the second, and that
step is the first one committed, which appends the row. A step that removes
one of a stored edge's two vertices leaves the row with both. In each case the
step stands on the bench alone, *Commit* is shown greyed with the commit's
sentence, and the line says it: `Not committed: Cannot commit edge #2: a stored
edge has at least 2 vertices, and this one has 1.` The next step that leaves
the item with two or more vertices is committed. The line is drawn in the error
colour, but for a new edge that has no row and whose number of vertices is what
refuses the commit (`AppState::edge_awaits_second_vertex`): every new edge
passes through that state, so its line is in the ordinary text colour.

**While Auto-Commit is ticked, *Commit* is shown only where the item holds
what its row does not** (`AppState::annotation_uncommitted`, which asks core's
commit of the item's kind whether it would write): after a refused commit,
after the stored row is deleted, after an undo back across a commit made with
the box clear, and after an image delete drops the row. Elsewhere it is
hidden, since it would do nothing. *Discard* and *Rename* stay.

**Ticking the box commits what the focused item holds uncommitted**, at once,
in its own version (`Committed distance #2 in dino`), as a click on *Commit*
would, so that a ticked box means the row holds what the panel shows. Where
that commit would be refused, nothing is committed and the line says why.
Clearing the box commits nothing: steps then stay on the bench until *Commit*,
as with no Auto-Commit at all.

**Undo, Discard and Delete do not depend on Auto-Commit.** An undo of a step's
version takes back the item and the row together. *Discard* takes the item
off the bench in a bench version and leaves the committed row. Deleting the stored
row is a direct edit that leaves the item with no row (§ "Deleting a
measurement"); *Commit* is then shown, and it or the item's next step adds
the row back as a new one, as committing an item with no origin does.

## Creating a measurement

A new measurement is started where its first endpoint is named, in the two
menus that set an endpoint, and finished with the steps above.

**Starting it.** `New Measurement from Here` is in Image Detail's context menu,
at the pixel the menu was opened at of the photograph shown
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Image Detail:
the context menu"), and in the 3D view's point menu, at the pixel that shows
the spot right-clicked on the point's patch, or its reference pixel off the
patch (§ "The spot under the pointer",
[viewport-navigation.md](viewport-navigation.md) § "The point context menu").
Any pixel of the photograph is
taken; it does not have to resolve, since the pixel is the stored measurement.
Both entries are offered whether or not an item is focused, after a separator
and before *Set Endpoint A Here* and *Set Endpoint B Here*.

Either one, in one version (`Put distance from IMG_0042@142,198 on the
bench`), puts a new measurement item on the node's bench with endpoint A at
that pixel and nothing else (`AppState::start_measurement`, which calls core's
`start_measurement`), focuses it, and raises Annotation View beside the panel
the gesture was made in, through `show_panel_beside` (G9): where Annotation
View is a tab behind that panel, it stays behind. With Auto-Commit ticked, the
same version appends the item as a new row, with endpoint B and the stated
distance absent (`Put distance from IMG_0042@142,198 on the bench and added
distance #5 in dino`, one `Edit` row), which its origin then names and which
is selected; the header says `From Distance #5: Commit replaces it`. With the
box clear, the item has no origin, so focusing it clears the selected
measurement, and the header says `From no stored row: Commit adds it as a new
row`. Its bench label is minted in core
from where it started, the image stem and the rounded pixel after `distance
from `, `distance from IMG_0042@142,198`, with the bench's collision suffix
(`distance from IMG_0042@142,198 (2)`) where another item holds that
([core/bench/bench.md](../core/bench/bench.md) § "Labels"). Its own label is
core's default, `measurement N`, the first `N` from 1 that no stored distance
measurement of the reconstruction and no measurement item on its bench holds,
which the header's **Label** field shows; its stated distance is empty, and
the **Stated distance** field shows *No stated distance* in grey, its hover
text naming the unit a bare number is in.

**Refused**, with the sentence as the entries' hover text and as one failed
`Bench` row: while a background task holds the node, and on a view-only bench
(`AppState::bench_edit_refusal`, in the view-only sentence that ends *then
start the measurement again.*), since every step that would finish the item
is refused there and it could never be committed; in the 3D view, where the
point has no reference pixel, with that section's three sentences, asked after
the node's; and for a pixel outside the image, in the commit's sentence
(*Cannot start a measurement there: endpoint A's pixel (640, 3) is outside
image 0, which is [0, 640) x [0, 480).*), which a menu opened over the
photograph does not name. A refused start pushes no version and raises
nothing. The 3D view's entry is greyed by `MeasurementStart::at_point`, which
the dock reads each frame for every node, so the entry on a point of any node
says what the step would.

**Finishing it.** Endpoint B's block says how to place it (§ "The edited
mode"), and *Set Endpoint B Here* in either menu places it (`Set endpoint B of
distance from IMG_0042@142,198 to IMG_0050.jpg (88.0, 301.5)`). The stated
distance and the label are typed into the header's fields. Each is a bench
step, so a mistake is undone like any other. With Auto-Commit ticked, each is
committed into the new row as it is made. With the box clear, a half-made
measurement waits on the bench, in the Scene tree's Bench Annotations group,
until it is finished or discarded, and *Commit* is not greyed for what is
missing: it appends the measurement as a new row (`Added distance #5 in
dino`) with endpoint B and the stated distance absent where they are not given
yet, as it does for any item whose origin resolves to none (§ "The commit").
With both endpoints
placed and no stated distance the item reads the reconstruction's distance,
a ruler's reading.

## Deleting a measurement

*Delete* in a distance's row menu in the Scene tree deletes the stored measurement
(`AppState::delete_annotation`): a direct edit of the reconstruction, as
deleting a point is, and not a bench step. One version (`Deleted distance #2 in
dino`), one `Edit` row, the node marked dirty. The rows after it move down by
one; the selected measurement follows, and every measurement item's origin
follows through the version graph. An item whose origin was the deleted row
stays on the bench with no row to replace, so committing it adds the
measurement back as a new row; with Auto-Commit ticked, *Commit* is shown for
it, and its next step adds the row back too (§ "Auto-Commit").

## Drawing measurements

**Which measurements are drawn.** The selected measurement, where its
reconstruction is visible, and the focused measurement item. A **Show all
measurements** option, off by default, draws every stored measurement of every
visible reconstruction as well, so a reconstruction with many measurements
stays readable, and the person who wants to see them all together asks for it.
Each view has its own: a checkbox in the 3D view's HUD, in its Layers section,
and one in Image Detail's toolbar ([viewport-hud.md](viewport-hud.md),
[multi-panel-image-browser.md](multi-panel-image-browser.md) § "Image Detail").
With it on, the selected measurement is drawn wider (3.5 points against 2) and
the others at 55% opacity, so the selected one is the brighter. A hidden
reconstruction draws none of its stored measurements; the focused item is the
bench's layer and is drawn whatever the node's eye says, as the bench layers
draw a focused track.

A stored measurement is drawn in its node's tint, or a light grey (`STORED_RGB`)
on a node drawn in its own colours. **The focused item is drawn as the bench's
layer**, in the bench's `in` violet and the bench layers' 2.5-point stroke, so a
person tells the measurement being edited from the stored one it came from when
both are drawn: with an item focused its origin is the selected measurement,
and the item is drawn over it. The selected endpoint's mark is drawn 1.6 times
larger, as the 3D view draws the selected observation's circle larger: on the
item while one is focused, and on the selected measurement otherwise. Every mark
and line has a dark halo so it reads over a bright photograph or cloud.

**In the 3D view** a drawn measurement puts a mark, a ring with a dot at its
centre, at each endpoint that resolves to a finite position, and a line between
the two where both do. The positions are the resolved ones put through the
node's display transform, as its points are. An endpoint at infinity or
refused draws nothing, and the other endpoint still draws its mark.

**The marks and lines are drawn in the scene**, by the bench figure's shader
into a layer of their own
([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "Depth against the
scene"), so a person sees how a measurement meets the geometry around it, as
the hidden part of a highlighted surfel's outline shows
([patch-rendering.md](patch-rendering.md)). A piece in front of the scene is
drawn at full strength, and a piece behind it at `BEHIND_OPACITY` (0.45) with
no fade with distance, so a measurement far behind the cloud is as findable as
one just behind it. A finite endpoint behind the near plane draws no mark, and
a line with one end behind it is clipped at the near plane, both by the pass
as it clips the bench figure's segments.

**The pieces.** Each piece is one instance of the overlay ribbon store, the
buffer the bench figure's segments share
([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "The overlay ribbon
store"), carrying its own colour and its sizes in points
(`viewer_3d::measurements::instances`):

- The line and its halo are segments.
- A mark is three instances: its ring's halo and its ring, each a ring, and
  its dot, a disc. Each is about the endpoint, and the pass turns it to face
  the eye, so a mark keeps its size on screen.
- The edges of a mark and of a line are anti-aliased over about one point.
- The line and its halo stop on screen at the outer edge of each end's ring,
  inset there by the ring's radius and half its stroke
  (`OverlayInstance::inset`). Drawn to the endpoint, the line's stroke would
  cross the inside of the ring to the dot, so the mark would read as a spiral
  rather than a ring around a dot, and would lie over the ring's stroke, where
  the two translucent strokes of a dimmed measurement add up to a brighter
  spot. The ring's halo, drawn before every stroke, bounds the join. An end
  clipped at the near plane has no ring and is not inset.
- Within the region every halo comes first, then every stroke (each
  measurement's line and then its rings), then every dot, each in the layer's
  order, so one measurement's halo never crosses another's stroke.

**The instances are built only when the layer is.** Nothing in an instance
depends on the camera, so the 3D view builds them when its
`MeasurementLayerCache` holds a layer other than the one they were built from
(by `Arc` pointer), which happens only when the layer's key changes, and
writes them into the measurements' region only then. Orbiting, zooming and
resizing the panel build and write nothing, even with *Show all measurements*
on over a thousand measurements.

**The layer's colours.** The layer is a texture of its own, cleared to
transparent every frame, that holds egui's premultiplied colours as egui's own
textures hold them. The view paints it over the scene, the grid and the axes,
where the overlay was painted, so egui composites a translucent colour (the
dimmed others, the halo) as it composited the overlay's, to within one level
in 255, on an sRGB window surface or an encoded one.

**The pull toward the eye.** An endpoint lies on the surface it was read from,
so a mark exactly there would be half in front of that surface and half behind
it. Every piece is therefore drawn toward the eye by `PULL_POINTS` (10.75: the
selected ring's radius and its halo) as a world length at its own depth.
Sized in points, the pull keeps a mark and its halo in front of a surface
turned up to 45 degrees from the view whatever the field of view and the
panel's height, while an occluder more than that length in front of the mark
still hides it. One panel point at view depth `d` is
`d · 2·tan(vfov/2) / height` long, so the pull is the same fraction of every
piece's depth (`toward_eye_fraction`, at most a quarter, and none for a panel
with no height), a uniform scale toward the eye: each piece moves along its
own line of sight, which leaves its projection where it was. The 3D view
computes the fraction once a frame and hands it to the pass with the panel's
pixels per point, and the vertex shader moves each piece by it, so the
instances need not change when the field of view or the panel does.

**Picking.** The pass writes no pick id and no depth, and the hit test below
reads the projected positions alone, so a measurement behind the scene is
hovered and clicked as one in front of it is. The hover text and the
off-screen indicator are drawn over the view.

**In Image Detail** a drawn measurement with an endpoint in the image shown
puts a mark at that endpoint's pixel, and a line between the two where both are
in that image. The mark is drawn whether or not the endpoint resolves, since the
pixel is the stored measurement; a refused endpoint's mark is in the warning
colour. A pixel that is not finite, which the file reader refuses but an
in-memory reconstruction can hold, draws no mark and so no line. An item with
one endpoint placed, such as a new one, draws that mark alone.

**Hover and click.** Hovering a mark or a line in either view shows the
measurement's row text beside the pointer: the Scene tree row's for a stored
measurement and, for the item, its label with its stated distance, where it
has one, and the reading, or with where each endpoint is while one is not
placed. The text is placed beside the pointer as G6 says, right of and below
it by default, and the pointer takes the pointing hand. A click on a
stored measurement's line selects the measurement (G1); a click on a mark selects the measurement and that endpoint,
as a click on the endpoint block does (§ "Endpoint gestures"), and a
double-click on it does what a double-click on the block does, camera view
through the endpoint's image turned toward its pixel. On the focused item a
mark's click selects that endpoint of the item, and a click on its line asks
for nothing, the item being focused already. **A mark, a line and the indicator
own their press** (G7): the press is taken when it lands
(`measurement_marks::follow`), so the 3D view neither orbits nor picks a point
under it, and Image Detail neither pans nor selects a feature's point under it.
An unmodified primary press is taken, and a Ctrl press (⌘ on macOS) on a mark
or a line, whose release is a Ctrl-click (G1): on the measurement or the
endpoint already selected it clears that selection, and a Ctrl drag from a mark
or a line moves nothing, not the view and not a handle. The indicator takes no
Ctrl press. The bench figure's handles and the eraser brush take a press first,
although the 3D view draws the marks and lines over the figure. The reach is 9 points
from a mark and 6 from a line, marks tried before lines and the topmost
measurement first.

**The handles.** In Image Detail the focused item's endpoint marks are handles:
the pointer takes the open hand over one and the closed hand while it is held.
Dragging one draws the mark at the pixel under the pointer, and the release is
the *Set an endpoint's image and pixel* step
(§ "Setting an endpoint by hand") with the image shown and that pixel, held
inside the image, so a drag past an edge lands on the edge: one version when
the drag ends, nothing while the button is down, and Escape abandons it. So does
any frame that does not draw the photograph pressed on as the selected one
(G13): another image selected, none, the photograph's image deleted, or the
panel covered by another tab. The mark is drawn where it was, and the release
does nothing, also once a photograph is drawn again.
`ImageDetail::carry_measurement_press` compares each photograph drawn with the
one drawn before it and its frame number, and `measurement_marks::follow`
abandons a press while the previous photograph is kept. A second pass of a
frame, a resize of the panel, or the photograph read again at another resolution
leaves the press held. A press that moves less than 3 points is a click.
While a press on a mark or an arrow's tip is held, a measurement's or an edge's,
Image Detail paints no text beside the pointer, neither the mark's hover text
nor the panel's hover tooltip, so that nothing covers the photograph where the
handle is dragged to; and it paints none while its context menu is open
(`ImageDetail::hides_hover_text`). When the press is abandoned, by Escape or
under G13, the tooltip comes back at once, with the button still down, and the
hover text of a mark or a line comes back when the button is up.
The item's marks are not handles where a step on it would be refused, on a
view-only bench or while a background task holds the node
(`AppState::bench_edit_refusal`), and a drag there asks for nothing. The
3D view has no handles: an endpoint's 3D position follows from its image and pixel
and is never set.

**A selected measurement off screen.** When no part of the selected
measurement's marks and line is inside the view, the view draws an indicator 24
points inside its edge: an arrow pointing toward the measurement, with its kind
and index (`Distance #2`) behind it. A click on either is the indicator's.

- In the 3D view the arrow points toward the projection of the midpoint of the
  two finite endpoints, or of the one finite endpoint. The direction on screen
  is the point's view-space `(x, −y)`: in front of the eye that is the
  direction of its projection from the view's centre, and behind it, where a
  projection lands on the other side, it is that projection reflected through
  the centre, so the arrow points the way to turn. A measurement with no finite
  endpoint has none. A click frames the measurement with
  `Viewer3D::frame_keeping_orientation`, as the double-click on its row does.
- In Image Detail, when an endpoint is in the image shown but outside the part
  the panel shows, the arrow points to that pixel, or to the midpoint of the
  two where both are in the image, and a click centres the panel on it at the
  current zoom (`Look::Pixel` with no zoom).

The indicator follows the selection only. With *Show all measurements* on, the
others are clipped as any scene geometry is.

## Drawing edges

Image Detail draws edges on the photograph it shows, on the model of the
measurements above, and the 3D view draws them in the scene (§ "Edges in the 3D
view"). The code of Image Detail's is
[image_detail/edges.rs](../../crates/sfm-explorer/src/image_detail/edges.rs), with
the vertices of other images in
[image_detail/edges/projected.rs](../../crates/sfm-explorer/src/image_detail/edges/projected.rs).

**Which edges are drawn.** The selected edge, where its reconstruction is
visible, and the focused edge item. A **Show all edges** checkbox in Image
Detail's toolbar, off by default and beside *Show all measurements*, draws
every other stored edge of every visible reconstruction as well: the panel
shows one image, so those with a vertex in that image. A hidden reconstruction
draws none of its stored edges, and the focused item is drawn whatever the
node's eye says. A stored edge with no vertex in the image shown draws nothing;
the focused item can, by its projected vertices below.

**What is drawn of one.** A mark at each vertex that is in the image shown, a
straight line between two vertices that follow each other in the edge where both
are in it, and the projected vertices and lines below. The marks, the lines, their halo, the colours and the widths are the
measurements': the node's tint or the light grey for a stored edge, 55% opacity
for the others and 3.5 points for the selected one with *Show all edges* on,
and the bench's violet for the focused item, drawn last, over the stored edge
it came from. The edges are drawn under the measurements.

**Projected vertices.** A vertex in another image that reads a position in space
(§ "The edge") is drawn in the image shown where that image's camera sees the
position:

- **Of the focused item,** every such vertex, and every line with such a vertex at
  an end, also in an image that none of its vertices is in.
- **Of a stored edge,** selected or not, the vertices just before and just after
  each vertex it has in the image shown, and the lines to them. The line on from
  there is not drawn. So *Show all edges* decides which stored edges show
  projected vertices, as it decides which are drawn at all.

A projected mark is a ring with no dot, and has no arrow and no ticks whatever
*Edge vertex annotations* says, since its tangent and its sides are of its own
image. It and its lines are drawn at 60% of the opacity of the rest of their edge
(`PROJECTED_OPACITY`), halo included, under the edge's other lines and marks. A
line is at the edge's full opacity only where both its ends are vertices of the
image shown. What is in front of a vertex is not looked at: one behind a surface
is drawn like any other.

**Where a projected vertex is.** Its position is projected with the image's pose and
the intrinsics the image was taken with, its own adjustments, its lens and its
rolling shutter included. One at infinity is drawn where its direction is seen. One
that reads no position, is behind the camera, is outside what the lens model covers,
or lands outside the photograph is not drawn. A fisheye's lens model covers the
directions out to where it folds back, past which it would put what is behind the
camera in the middle of the picture, and never the last 0.003 radians around
straight behind. With a rolling shutter a direction is covered only where it would
land within the photograph's own size of it without the shutter, since far outside
the shutter's step leads back into the picture. An image with no pose shows no
projected vertex. An image of a rig has its own pose, and needs nothing else.

**Where a line to one runs.** It is the segment between the two positions as the
lens shows it, a curve under a wide lens or a rolling shutter, as the outline of a
patch is drawn: it is sampled until each drawn part is within 0.1 pixels of the
photograph from that curve. It is cut off at the photograph's border and where the
lens model ends, so the line to a vertex behind the camera or outside the photograph
is drawn as far as it is seen. There is no line to a vertex of another image that
has no position. A vertex of the image shown that has none still has its pixel, and
the line from it is straight to where the other is drawn. A line ends on the mark of
a vertex of the image shown, which may be a fraction of a pixel from where its
position projects; that difference is spread along the line. On a panorama a line
that crosses the seam is drawn at both borders. Two vertices of the image shown are
joined by a straight line, as the ends of a distance are. While a vertex is dragged
its projected lines are straight to the other ends, and the release, which gives it
another position, draws them as curves again.

**The tangent and the sides.** At each vertex of the image shown a short arrow points along the
stored tangent, and a short tick at a right angle to it points toward each side
that is flagged as having a surface. The sides are a driver's, driving along
the edge in the direction of increasing vertex index: with the tangent
`(tx, ty)` in image pixels, `y` down, the right is `(-ty, tx)`, so a tangent to
the right in the image has its right below it
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md) § 12
"Annotations"). The arrow is 26 points from the vertex to its tip, and a tick
is 10 points long from the ring of the vertex's mark, at any zoom, so the
selected vertex's larger mark hides none of its tick; neither length states a
value. The checkbox **Edge vertex annotations**, on by default and beside *Show
all edges*, shows or hides the arrows and the ticks of the stored edges, and
leaves the marks and the lines. The focused item's arrows and ticks are drawn
whatever it says, since its arrows are handles.

A vertex whose pixel is not finite, which only a value built in memory holds,
draws no mark and no line, and one whose tangent has no length draws no arrow
and no tick. A vertex of an image the reconstruction lacks is never in the
image shown.

**Hover and click.** Hovering a mark or a line shows the edge's row text, the
Scene tree row's for a stored edge and, for the item, its label on the bench
with its own label and its counts. A click on a stored edge's line
selects the edge and a Ctrl-click clears it (G1). A click on its mark selects
the edge and that vertex, as a click on the vertex's row does, a Ctrl-click on the
selected one deselects the vertex alone, and a double-click on a mark also
enters camera view through the vertex's image, turned
toward its pixel (G2).

**A projected mark** of any drawn edge takes the same three gestures. A click
selects its vertex, and the stored edge, and the image shown stays, since the
photograph clicked in shows the vertex too (G1;
`AppState::click_projected_vertex`). A double-click goes to the vertex's own image,
in camera view, as from any of its marks (G2). The hover text has one more line, `Vertex 7,
placed in IMG_0012.jpg`. It is no handle: its vertex is a pixel of another image,
so the pointer over it is the pointing hand and a drag from it changes nothing.

**The focused item's handles.** The marks of the focused edge item in the image
shown and the tips of their arrows are handles, on the model of an endpoint's (§ "Drawing
measurements"):

- **A drag of a mark** moves the vertex to the pixel under the pointer, held
  inside the photograph, and keeps its tangent and its flags.
- **A drag of an arrow's tip** turns the vertex's tangent toward the pointer. The
  arrow keeps its length on the screen, so how far the pointer is from the vertex
  states nothing. A release inside the vertex's mark as it is drawn,
  within 5 points of the vertex, or 8 where it is the selected one, gives no
  direction and changes nothing.

The vertex is drawn as a release would leave it while the button is held, with
its lines, arrow and ticks, and the release makes one step on the item
(`AppState::edit_edge`), so a drag is one version, one Action Log row and
one undo, committed with the item where Auto-Commit is ticked. Escape abandons
the drag, and so does any frame that does not draw the photograph pressed on
as the selected one, as for an endpoint's handle (G13), which
also abandons a press that has not moved, so that it selects nothing. A
Ctrl drag moves nothing, and a press that travels no more than 3
points is a click. The step is not made where the item no longer has the vertex
pressed at that index and pixel, or the panel shows another image. While
the bench takes no step (a background task holds the node, or the bench is
view-only) there are no handles and a drag changes nothing.

- **A click** on a mark or a tip selects the vertex and a Ctrl-click on the
  selected one deselects it (G1; [bench.md](bench.md) § "The selected vertex").
  The selected vertex's mark is drawn 1.6 times as large as the others, on a
  stored edge too, as a selected endpoint's is.
- **A double-click** on either enters camera view through the vertex's image as
  one on a stored edge's mark does, and leaves the item focused.
- **A right-click** on a mark puts *Remove Vertex N* in the photograph's menu
  ([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Image Detail:
  the context menu"), whose other entries act on the pixel (G3). On a projected
  mark it puts *Move Vertex N to This Image* before it, which gives the vertex the
  place *Switch image…* offers in this photograph.

A click, a Ctrl-click or a drag on the item's **line** changes nothing.
While *Add vertices* is on, an unmodified press adds a vertex instead of any of
these (§ "Adding vertices").

**The sign of a vertex in another image.** A vertex whose previous or next
vertex is in another image and is not drawn where it projects has a sign for it: two overlapping squares, the
usual picture of another page, in the edge's colour on a dark square 18 points
wide, which neither a mark nor an arrow is. It is drawn for every edge drawn, a
stored one whatever *Edge vertex annotations* says, and for the focused item.

- **Where.** The sign of the next vertex is 44 points from the vertex along the
  tangent, past the arrow's tip, and that of the previous vertex 28 points
  behind it, at any zoom. A vertex with both neighbours in other images has
  both. A sign that would be cut off by the panel is turned about its vertex, by
  the smallest multiple of 22.5 degrees that puts it inside the panel and off
  the vertex's other sign. A vertex outside the panel has none. Its place says
  only that the edge goes on in another image, not where it goes there.
- **Hovering** it shows the pointing hand and `The edge goes on in IMG_0004.jpg,
  at vertex 3. Click to show it.`
- **A click** shows that image and selects that vertex, on the item or on the
  stored edge, as a click on the vertex's row in Annotation View does. A drag
  from it moves nothing. A Ctrl press is left to what is under the sign.
- **The press.** A sign owns its press (G7) and is tried after the marks and
  the tips and before the lines.

**The press.** An edge's marks and lines own their press (G7), the focused
item's as a stored edge's do: it pans and zooms nothing, and takes no feature's
point under it. The reaches are the measurements', and the two kinds are tried
in one order: a measurement's mark, an edge's mark, the tip of an arrow of the
focused item, a measurement's line, an edge's line, the topmost first within
each. So where the item is drawn over the
stored edge it came from, or over another edge, its mark is taken before the
other's mark and its line before the other's line. Another edge's mark under
the item's line is taken before the line, as one measurement's mark is before
another's line. The pointer takes the open hand over a handle, the closed hand
while one is dragged, and the pointing hand over the rest, and the hover text
is that of the one a press would take, with none while a press on a mark or a
tip is held (§ "Drawing measurements"). A right-click is not theirs, as it is
not a measurement's: it opens the photograph's menu at that pixel and selects
nothing (G3).

A tip is taken before a line, so an arrow that points along the line to the next
vertex can be dragged. A mark is taken before a tip, so where the next vertex's
mark is over the tip, zooming in reaches the tip: the arrow stays 26 points long
and the mark moves away from it. The tips of a stored edge's arrows take no
press. Of several vertices of the item whose marks, or whose tips, are at one
place, the selected one is taken, and with none of them selected the last in the
edge's order, which is drawn on top. A row in Annotation View selects any of
them, so each can be dragged off the others.

Within one edge a press inside the ring of a vertex of the image shown is that
vertex's, whatever projected mark is near it, so that it can be dragged. Outside
those rings the press is the nearest mark's within reach, of either kind, and a
projected mark over another is reached by zooming in.

**The layer is built when it changes.** `EdgeLayerCache` holds the drawn
vertices grouped by image, and builds them again only when what they are read
from changes: the reconstruction shown and its document serial, tint and
visibility, the selected edge, the focused item, and *Show all edges*. The
selected vertex and whether the item has handles are read on every frame, and
neither builds the layer again. A frame reads the vertices of the image shown
in place, so panning, zooming and going to another image build nothing, and
what lies outside the panel is not painted. The projected vertices and lines are
worked out once for the image shown, in its pixels, and again only when the layer
is built or another image is shown. The document serial covers the poses, the
cameras, the adjustments and the positions the vertices read.
A drag changes one vertex as it is drawn, and copies nothing else.

## Edges in the 3D view

The 3D view draws an edge in the scene, as it draws a measurement (§ "Drawing
measurements"). The code is
[viewer_3d/edges.rs](../../crates/sfm-explorer/src/viewer_3d/edges.rs), and the
arrows and surfaces at a vertex are worked out in
[annotations/edge/shape.rs](../../crates/sfm-explorer/src/annotations/edge/shape.rs).

**Which edges are drawn.** The selected edge, where its reconstruction is
visible, and the focused edge item. A **Show all edges** checkbox in the HUD's
Layers section, off by default and beside *Show all measurements*, draws every
other stored edge of every visible reconstruction as well. A hidden
reconstruction draws none of its stored edges, and the focused item is drawn
whatever the node's eye says. The option is the 3D view's own, apart from Image
Detail's of the same name.

**The marks and the lines.** A mark at each vertex that has a finite position
under its side flags, and a line between two vertices that follow each other in
the edge where both have one. A vertex with none is not drawn, and the edge is
broken there; its row in Annotation View says why it has none. The marks, the
lines, their halo, the widths and the colours are the measurements', as in Image
Detail. A selected vertex's mark is 1.6 times as large as the others. The edges
are drawn under the measurements.

**The arrow.** At each vertex drawn, an arrow points along the vertex's tangent, in the plane
of the patch the position is read from. The rays of the vertex's camera through
the pixels half a pixel after and half a pixel before the vertex along the
tangent are met with the plane through the position, and the arrow has the
direction from the second place to the first. So, seen from that camera, it
covers the tangent drawn in the photograph.

**The flagged sides.** For each side flagged as having a surface, a small
translucent rectangle has one side on the arrow's line, starting at the vertex,
and reaches out toward the flagged side. It is
in the plane of the patch that side's own position is read from, and starts at
that side's position. Where both sides are flagged and one surface is behind the
other, one rectangle is therefore at the vertex and the other apart from it, on
the other surface. The right is at a right angle to the arrow in the plane, on the
side that a person looking from the vertex's camera sees as the driver's right.
A flagged side with no patch in reach has no rectangle.

**The plane** is the patch's own, also for a patch with a measured surface: the
position is then on the measured surface, and the arrow and the rectangle lie as
the patch does. Neither is drawn on a plane that the camera sees at less than 5
degrees, the bar the bench's plane handles have
(`bench::geometry::MIN_PLANE_ANGLE_DEG`), since there a small error in the normal
turns the arrow by a large angle.

**Their size** is in the scene, not on the screen. An arrow is as long as its
patch's half-extent (the geometric mean of the two), and at most a twentieth of
the distance from the vertex's camera, so a very large patch gives no very long
arrow. A rectangle is as long as an arrow on its own patch and 0.6 of that wide.
The arrowhead is 0.35 of the arrow. The arrow starts at the outer edge of the
vertex's ring, and where the view is so far away that the whole arrow is inside the ring,
neither it nor its head is drawn.

**Edge vertex annotations**, a checkbox beside *Show all edges* and on by
default, shows or hides the arrows and the rectangles, and leaves the marks and
the lines. It covers the focused item too, unlike Image Detail's, since the 3D
view has no handles.

**Hover, click and the indicator** are the measurements'. Hovering a mark or a
line shows the text Image Detail shows for it. A click on a stored edge's line
selects the edge; a click on a mark selects that vertex and its image; a
Ctrl-click clears either (G1); and a double-click on a mark enters camera view
through the vertex's image, turned toward its pixel (G2). A click on the item's
line asks for nothing. A mark and a line own their press (G7) and the arrows and
the rectangles take none. The order is Image Detail's: a measurement's mark, an
edge's mark, a measurement's line, an edge's line. When no part of the selected
edge's marks and lines is in view, an arrow at the view's edge labelled `Edge #2`
points toward the mean of its vertices' positions, and a click on it frames them.

**The layer is built when it changes.** `EdgeLayerCache` builds the layer, and
the instances of the overlay ribbon store with it, only when what they are drawn
from changes: the two options, the selected edge and vertex, the focused item,
and each drawn node's document serial, display transform and tint. The readings
are the node's cached ones and are read only then. Orbiting, zooming and resizing
the panel build and write nothing.

## Adding vertices

An edge is drawn in Image Detail: *New Edge from Here* starts one, and while
**Add vertices** is on each press on the photograph adds a vertex at the end of
it. Each vertex is the step `create_bench_edge` or `add_bench_edge_vertex`
makes. The state is
[bench/annotation/adding.rs](../../crates/sfm-explorer/src/bench/annotation/adding.rs)
(`AppState::adding_vertices`), and what the panel draws and takes presses with
is
[image_detail/new_vertex.rs](../../crates/sfm-explorer/src/image_detail/new_vertex.rs).

**Starting an edge.** `New Edge from Here` in the photograph's menu
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Image Detail:
the context menu") turns *Add vertices* on and marks the pixel the menu was
opened at as the place of the first vertex: its mark and its two ticks, with no
arrow, since it has no direction yet. A focused item is unfocused, and Annotation
View, which has the sides of the vertex to come, is raised as *New Measurement from
Here* raises it, never over Image Detail. A drag that begins within 9 points of the
mark puts the first vertex
at the mark's pixel; one that begins elsewhere puts it where it began. The
vertex puts the edge on the bench and focuses it, so an edge given up before
its first vertex leaves no item and nothing to undo.

**The toggle.** *Add vertices* is a checkbox in Annotation View, under its *Edit*
box: a person uses that panel beside Image Detail or the 3D view, and the controls
of an edge are all in it. It is there with an edge item focused, and ticking it adds
to that edge, so an edge put on the bench from a stored one is extended the same way.
It is there too with no annotation selected, and ticking it starts a new edge with no
place marked, whose first vertex is wherever the first drag begins. Ticking it brings
Image Detail to the front, where the presses go, unless Annotation View is a tab of the
same group, since the person is working in that one
([panel-layout.md](panel-layout.md) § "A raise from a gesture"). It is greyed, with the reason as hover text, on a view-only bench and
while a background task holds the node, but never while it is on. The code is
`AnnotationView::show_add_vertices` in
[annotation_view/edge/sides.rs](../../crates/sfm-explorer/src/annotation_view/edge/sides.rs).

**The next vertex's sides.** While it is on, **Next vertex:** under it has the two
toggles *Surface on left* and *Surface on right* of the vertex about to be added,
by the rule of § "The side controls", as the ticks of the vertex drawn at the pointer
show them. They start as the last vertex's flags, and as both for the first. A click
on one changes what the next vertex is given and makes no step; the vertex after it
copies that vertex. They are named `next vertex surface on left` and `next vertex
surface on right` in the widget listing.

**A press.** While it is on, every unmodified left press on the photograph adds
a vertex at the pixel under it, also where it lands on a mark, an arrow's tip, a
sign or a line of an edge or a measurement: the toggle is a tool, and it does
what its label says (G10).

- **A drag** before the release sets the tangent, from the pixel pressed toward
  the pointer. How far it goes states nothing. The pointer has to be more than
  5 points from the vertex, the radius of its mark, as for a release of an
  arrow's tip; a shorter drag is a click.
- **A click** takes the tangent core offers for the vertex
  ([`../core/bench/editable-annotation.md`](../core/bench/editable-annotation.md)),
  which at the end of an edge is the direction from the last vertex. It adds
  nothing where core offers none: the first vertex, and a vertex whose
  last vertex is in another image. The hint
  then says that a drag is needed, and no Action Log row is written.
- **A click on the last vertex** adds nothing either, wherever the vertices
  before it are, and the hint says so: two clicks at one place are one vertex,
  and the direction between them states nothing. *On* it is inside its mark as
  it is drawn, within 5 points of the vertex, or 8 where it is the selected one,
  the reach within which a released arrow's tip changes nothing. A drag from
  there adds a vertex, and so does a click once zooming in has moved the place
  out of the mark.
- The release makes one version, one Action Log row and one undo, committed with
  the item where Auto-Commit is ticked, which stores the edge from its second
  vertex on. A step that is refused is one failed row, and *Add vertices* stays
  on. The second click of a double-click adds nothing and zooms nothing.
- The added vertex does not become the selected vertex. A later vertex does not
  change the tangent an earlier one was given.
- A press that began on a photograph that is no longer the one drawn adds
  nothing (G13), nor does one held while *Add vertices* goes off, nor the press
  that closes an open menu.

**What stays as it is.** A middle or right drag, a Shift drag, the wheel and a
pinch pan and zoom the photograph. A Ctrl press keeps its meaning. A
right-click opens the photograph's menu, with *Remove Vertex N* on a mark of the
item. A press beside the photograph is not the tool's.

**What is drawn.** Under the pointer, which is a crosshair, the vertex a click
there would add: its mark, the arrow of the offered tangent, the ticks of its
side flags and the line from the last vertex where that is drawn in the image
shown, at 55% opacity. From a projected last vertex the line is straight, and as
much fainter as the lines to one are. The edge's projected vertices are drawn as
they are with *Add vertices* off. Where no tangent is offered there is no arrow, and the ticks are
drawn as for an edge that runs up the panel. While the button is held, the
vertex is drawn where it was pressed, at full opacity, with its arrow toward
the pointer. Over the last vertex's mark, where a click adds nothing, no vertex
is drawn before the press, nor while it is held until a drag gives it a
direction. No text is drawn beside the pointer.

**The hint.** A row of its own above the photograph, below the toolbar, says
what the next press does, so it covers neither the pointer nor the drag. It is there
whenever *Add vertices* is on, so a person whose Annotation View is closed or behind
another tab still sees that a press adds a vertex, and that Esc stops it:

| When | The hint |
|---|---|
| An edge with no vertex | `Drag to place the first vertex and its direction. Esc: stop.` |
| The last vertex is in the image shown | `Click to add a vertex, or drag to set its direction. Esc: stop.` |
| The last vertex is in another image | `Drag to add a vertex and its direction: the last vertex is in another image. Esc: stop.` |
| After a click that added nothing | `A click gives the first vertex no direction. Press and drag to place it. Esc: stop.`, `A click on the last vertex adds nothing. Press and drag, or click elsewhere. Esc: stop.` or `A click gives no direction here: the last vertex is in another image. Press and drag. Esc: stop.` |
| No photograph is shown | `Show a photograph to add a vertex in it. Esc: stop.` |
| The bench takes no step | `No vertex can be added now.`, the reason and `Esc: stop.` |

At each panel width the row is as high as the highest of these texts but the
last, from the start of the edge on, and no text names an image, so the
photograph does not move from one press to the next. A longer reason that the
bench takes no step is shortened with `…`, with the whole of it as hover text, and
the hint still ends in `Esc: stop.`

**Continuing in another photograph.** Showing another image of the
reconstruction leaves *Add vertices* on, and the next press adds its vertex
there, at the end of the edge.

**Turning it off.** Escape, a click on the checkbox, another focused item or
none, the edge's item leaving the bench, which an undo of its first vertex does
too, and closing Image Detail. An edge with no vertex yet is also given up when
another reconstruction is selected and when the *Edit* box is cleared. With Image
Detail behind another tab it stays on, and the checkbox shows it and turns it off.
Escape does nothing else in that press and
abandons a held one; it is left to a text field that has the keyboard, an open
menu, a dialog, and the panel in front where Image Detail is behind another
tab. **While a mouse button is held, Escape is that press's**, in whichever
panel it began: it turns *Add vertices* off only where the press is one that
adds a vertex. So it cancels a stroke of the eraser brush or a drag of a bench
handle, does nothing during a drag that pans, and leaves *Add vertices* on; a
stroke keeps the key until it is finished, a few frames after its release. The
item stays focused. An undo of any vertex but the first leaves *Add
vertices* on, so vertices are taken back one at a time. A redo of the first
vertex puts the item back and turns nothing on.

*Add vertices* is no part of a version. Turning it on or off is one `Display`
row, `Add vertices on` or `Add vertices off`, and over MCP `get_widgets` reports
the checkbox and `press_key`, `click` and `drag` work it as a person does.

## The side controls

On which sides of the edge there is a surface is set on the vertex's own row in
Annotation View. The code is
[annotation_view/edge/sides.rs](../../crates/sfm-explorer/src/annotation_view/edge/sides.rs).

- **Surface on left** and **Surface on right**, on each row of an edge item:
  checkboxes that show the row's vertex's two flags, a click setting or clearing one
  and keeping the other. A vertex has at least one flag set, so where one alone is
  set its checkbox is greyed, and its hover text says so in words of its own: *A
  vertex needs a surface on at least one side, and vertex 3 has one on the right
  alone. To clear it, tick Surface on left first.* The step's own refusal is about the
  vertex the click would leave, with neither flag set, and stays the step's and the
  MCP tool's.
- **Sides to All Vertices** gives every vertex of the edge, in every image, the two
  flags of the vertex whose row it is on, one step. It is a small button on the
  selected vertex's row, named `vertex 3 sides to all vertices`, and an entry of the
  right-click menu of each row. It is on a row, and not beside the edge's other
  buttons, so that the row says whose flags are copied. The button is beside the two
  checkboxes and, where the panel is too narrow, under them, after *Switch image…* or
  on a line of its own. Every row keeps the room
  for it, so that selecting a vertex moves no row under the pointer, and the second
  click of a double-click on a row is the row's, not the button's. The second click of
  a double-click on the button, which the first has greyed, does nothing. Where every
  vertex has those flags, and the step would change nothing, both are greyed with *Every
  vertex of edge #2 has the sides vertex 3 has already.*

All are greyed, with the reason as hover text, while a background task holds the node
and on a view-only bench. A click makes the step `set_bench_edge_vertex_sides` or
`set_bench_edge_sides` makes, through `AppState::edit_edge`: one version
with the row `Set the sides of vertex 1 of edge #2 to left` or `Set the sides of
edge #2 to left`.

The same two checkboxes set the sides of the vertex about to be added, while *Add
vertices* is on (§ "Adding vertices", "The next vertex's sides").

## MCP

The panel's content is reachable over MCP ([mcp-server.md](mcp-server.md)):

- `get_scene` gives each reconstruction an `annotation_counts` block, by kind,
  and its `selection` block carries `annotation`, the selected annotation of
  either kind (its reconstruction label, `annotation_kind`, `distance` or `edge`,
  and `annotation_index`), and `vertex`, the selected vertex's index, or null:
  for a distance 0 is endpoint A and 1 endpoint B.
- `list_annotations` lists every annotation of a reconstruction, the distances
  and then the edges, each with the text its Scene tree row shows and its
  vertices, a distance's two being its endpoints, and a distance with the
  result's numbers.
- `get_annotation` gives one annotation whole: each vertex, for a distance with
  its endpoint's resolution with every candidate, or its refusal, and beside
  them the result and the median line.
- `select_annotation` selects an annotation as a row click does, and, naming
  a `vertex` (for a distance 0 or 1), that vertex as a click on its row or block
  does, including the reveal. It replaces the selected annotation, of either
  kind.
- `put_annotation_on_bench` is a row's double-click without the raise and the
  framing, and where the item is on the bench already its reply's `report`
  says so and names it; `set_bench_annotation_label` and
  `set_bench_stated_distance` are the header's two fields, and
  `commit_bench_annotation` is *Commit*, each on the item named or the focused
  one; `delete_annotation` is *Delete*. Each of them but the stated distance's takes
  either kind.
- `get_annotation_auto_commit` and `set_annotation_auto_commit` read and set
  *Auto-Commit*, the set through the checkbox's own call, so a tick commits
  what the focused annotation item holds uncommitted.
  `create_bench_distance`, `set_bench_annotation_label`,
  `set_bench_stated_distance`, `set_bench_distance_endpoint`,
  `create_bench_edge` and the edge item's eight step tools follow it, and each
  reply carries
  `auto_commit`, `committed` (the row the item was committed under, or null)
  and, where the commit was refused, `commit_refused` (§ "Auto-Commit").
- `get_distance_endpoint_views` gives the offers of an endpoint's *Switch
  image…* popup, refused in the button's words, and
  `set_bench_distance_endpoint` moves an endpoint to any pixel inside an
  image, not only an offered one, refusing a pixel outside it in the commit's
  sentence (§ "Switching an endpoint's image"); it is the step the block's
  fields and the two menus' *Set Endpoint … Here* make.
- `get_edge_vertex_views` gives the offers of a vertex's *Switch image…* popup,
  refused in the button's words, each with the tangent and the side flags the vertex
  has there, and `set_bench_edge_vertex` with one's image, pixel and tangent makes
  the switch (§ "Switching a vertex's image").
- `get_point_reference_pixel` gives a point's reference pixel, refused in the
  3D view's entries' words (§ "The spot under the pointer"), so an agent places
  an endpoint from a point as that menu does for a right-click off the point's
  drawn patch, passing its `camera_image` and `pixel` to
  `set_bench_distance_endpoint`, or starts a measurement there, passing them
  to `create_bench_distance`. It has no pointer, so it gives no spot on the
  patch; a right-click through `click` in the 3D view does, as a person's
  does.
- `create_bench_distance` is *New Measurement from Here* without the raise:
  the item with endpoint A at a pixel of a camera image, put on the bench and
  focused, refused in the panel's words (§ "Creating a measurement").
- `get_annotation` naming an `item` gives a measurement item on the bench
  with its live readings and its `origin`, and `get_bench` lists measurement
  items beside tracks. `focus_bench_item`, `unfocus_bench_item`,
  `rename_bench_item` and `discard_bench_item` work on a measurement item as on
  a track.
- `screenshot` accepts `annotation_view` as a `panel_name`.
- `get_viewer_3d_display` and `set_viewer_3d_display` carry the 3D view's
  *Show all measurements* as `show_all_measurements`, *Show all edges* as
  `show_all_edges` and *Edge vertex annotations* as
  `show_edge_vertex_annotations`, and
  `get_image_detail_display` and `set_image_detail_display` carry Image
  Detail's three under the same names. No tool sets an
  endpoint's 3D position.

## Artificial measurements

One checked-in reconstruction has measurements:
`seattle_backyard_ground_truth_v01.sfmr` holds the three tape-measured
distances its scale comes from, all with both endpoints in one image, and no
test reads them. The `dino_dog_toy` ground truth holds none of the four
tape-measured distances its own scale comes from. Three
distances in one image do not cover the cases the panel shows, such as
endpoints in two images, a refused endpoint or a bad measurement among good
ones, so measurements for those are made, never checked in, in three ways.
Adding measurements to a checked-in file keeps its name, since the `_vNN`
suffix versions the reconstruction's cameras, poses, points, tracks and patch
frames, and measurements change none of those.

**In Rust tests** (`sfm-explorer` lib tests, headless): a small synthetic
reconstruction built in the test
([annotations/distance/fixture.rs](../../crates/sfm-explorer/src/annotations/distance/fixture.rs)),
as the resolver's tests build theirs, whose five measurements cover two
endpoints in one image, endpoints in two images, a refused endpoint, an
endpoint at infinity, and a bad measurement among good ones, each with a
reading known by construction.

**In `ui_basic`**: a copy of the seoul bull ground truth written to a
temporary directory with two distance measurements, recording the dataset as
its workspace.

**For screenshots and for a person or an agent trying the panel**:
[scripts/measurements/add_artificial_measurements.py](../../scripts/measurements/add_artificial_measurements.py)
reads a reconstruction, gives it a set of distance measurements, and writes the
result to a path it is given, refusing a path under `test-data/`. Its endpoints
on points are observations' keypoints that resolve alone to their own point, so
each lands on texel `(0, 0)` of a known point's patch, and its stated distances
are the reconstructed distances times a known factor, so the expected error is
known. It writes, in order:

| Case | How it is made |
|---|---|
| Both endpoints in one image | two observations' keypoints in the image with the most observations, stated at `--factor` (default 1.02) times the reconstructed distance, in centimetres |
| Endpoints in different images | keypoints of observations in two images, at the same factor |
| A second one in one image | two more keypoints of the first image, at the same factor |
| One bad measurement among good ones | two keypoints of the second image, at `--bad-factor` (default 1.2), so the header's median line flags it |
| An endpoint that is refused | a pixel of the first image no square reaches, from a grid over the image |
| An endpoint held by several squares | a pixel two squares hold, the midpoint of two nearby keypoints or a keypoint another square holds too, where one is found among the first observations of the images |

`--no-unit-copy` writes the same set to a second copy with `world_space_unit`
cleared. The copy is written through `SfmrReconstruction.save` with the
source's workspace, so the viewer finds the photographs wherever the copy is
written. The ground truths are in metres, so the copies with a unit report
errors in real units. A point at infinity is not in every ground truth, so the
at-infinity case is covered by the Rust tests.

## Testing

- **The readings** (`annotations/distance/tests.rs`): with a unit, the error and
  implied scale against hand-computed values; without one, the scene distance
  and the length of a scene unit; a file in metres with a measurement in
  inches; a refused endpoint and one at infinity naming their side; a node
  under a scaled display transform reading the same as at the identity while
  its drawn endpoints scale; the row text of each case; the median line
  flagging the bad measurement and absent with one reading; the readings
  resolved once per version (the same `Arc` twice, a new one after an edit).
- **The selection** (`annotations/distance/tests.rs`): selecting a measurement selects
  nothing else and clears the selected vertex; selecting an endpoint selects its image
  with a reveal of its pixel and keeps the selected point, and another image
  clears it; deleting an image moves the selection with its measurement or
  clears it; undo and redo keep or clear it as § "The selection" says. An endpoint
  that the delete moves to another image stays selected
  (`bench/annotation/selected_vertex/tests.rs`).
- **An extrapolated endpoint** (`annotation_view/tests.rs`,
  `scene_graph/tests.rs`, `measurement_scale_prompt/tests.rs`,
  `mcp/tests/annotations/distance.rs`): its block, its row's hover text, the
  scale dialog and the wire each say how far past the border it is, and its crop
  shows the photograph past its pixel. Over a hole of a measured surface they
  name the surface's edge instead, and the patch has a cross; the *Switch
  image…* popup's sentence says which place its rows are.
- **The Scene tree** (`scene_graph/tests.rs`): the group absent on a node
  with no measurements and present with one row per measurement; a row's click
  selects it and asks for nothing else; a double-click asks for it to be
  opened, which the panel keeps once; a right-click selects nothing.
- **An edge in the panel** (`annotation_view/tests/edge.rs`): a stored edge's
  title, label, count line and vertex rows, with no toolbar; an item's
  toolbar, origin line and own label in its field, its rows following a step on
  the item
  while the stored edge's stay, and its label on the bench changed by a rename;
  each row's position, patch and distance past its border, what the other side has,
  and why there is no position, on an edge along a cliff, and an item's following a
  step on its flags;
  the Auto-Commit box ticked with no *Commit*, a click on it asking for each
  change, its hover texts, and *Commit* shown with it cleared; an item of one
  vertex with *Commit* greyed in the commit's own sentence and the line in the
  text colour, both gone with a second vertex, and the line in the error colour
  under an open camera model proposal and for a stored edge cut to one vertex;
  the label field's Enter, loss of focus, Escape and unchanged text, its greying
  by a task and on a view-only bench, its text kept while the line goes away and
  dropped when another item is focused, and its width;
  *Commit*, *Discard* and *Rename* naming the item, and *Discard* and *Rename*
  greyed while a task holds the node; a vertex row's click,
  Ctrl-click, double-click, Ctrl double-click, right-click and hover; a stored
  edge's and an item's row each asking for its vertex, and the selected vertex's row
  drawn as selected on both; a vertex
  of an image past the image set taking none of them; an empty, blank, very
  long or two-line label taking one line; an edge of 600 vertices drawing only
  the rows in view, and its last row clicked after a scroll; rows of five and of
  six lines with the same space between them; a row's text
  shortened to a narrow panel; an item's row's pixel fields and drop-down asking for
  steps on its own vertex with another selected, text that is no number refused; its
  side toggles, their hover texts, the only flag set greyed, and a task greying every
  control; a stored edge's rows without controls; a field typed in kept while its row
  is scrolled out, and put back where its row gets another vertex, also one at the same
  coordinate of the same image; an open *Rename* field closed by the focus of
  another item of either kind; the empty state's links, the last of a long list
  clicked after a scroll, and its line for a reconstruction that stores neither
  kind; and the
  **Edit** box's state, hover text and greying. `annotation_view/tests/layout.rs`
  covers an edge with long names at every width and that a row's height holds what is
  in it, `dock/tests.rs` the block's steps with undo, redo and Auto-Commit, the vertex
  row's effect on the vertex, the image and the camera and the edge's requests reaching
  their steps, and `bench/annotation/tests.rs` the box's steps and *Commit*'s
  refusals.
- **Edges in Image Detail** (`image_detail/edges/tests.rs`): a mark at each
  vertex in the image shown and a line only between consecutive ones; the
  arrow's tip and each tick at explicit positions at zoom 1 and under a zoom
  and a pan; *Edge vertex annotations* off hiding the arrows and ticks alone;
  what *Show all edges* draws, in which order and width, and what a hidden
  node draws; a click, a double-click, a Ctrl-click, a drag and the hover on a
  stored edge; a click and a double-click on the focused item's mark over a
  tracked feature, over nothing and over another stored edge, none of which
  reaches what is under the mark, and a Ctrl-click, the hover and a
  right-click there; a click and a double-click on the item's line; a mark
  tried before a line of either kind, and another edge's mark before the item's
  line; the layer built once for each change and not for another image; and
  coincident, non-finite and out-of-view vertices and an item of one vertex.
  `dock/tests.rs` covers the gestures' effect, the item staying focused after a
  double-click on its mark, and the two checkboxes in a narrow toolbar, and
  `mcp/tests/display.rs` the two fields and their Action Log rows.
- **Edges in the 3D view** (`viewer_3d/edges/tests.rs`): the edge broken at a
  vertex with no position; the pieces drawn with *Edge vertex annotations* on and
  off, the rectangles under the lines; what *Show all edges* draws, on and off,
  and what a hidden node draws; a click, a double-click and the hover on a mark
  and on a line, a click where the edge is broken, and one where a measurement
  and the edge are at one place; the indicator, and the framing its click asks
  for; the display transform; and the layer built once for each change and not
  for the camera. `annotations/edge/shape/tests.rs` covers the arrow and the
  rectangles: each side on its own patch and on the driver's side of the arrow,
  on a patch turned away from the camera, and under a fisheye lens; a patch
  seen nearly edge-on, a huge patch, and a measured surface. `app/tests.rs`
  covers the framing by a double-click on the row, and `mcp/tests/display.rs` the
  two fields.
- **The edge item's handles** (`image_detail/edges/tests/handles.rs`): a drag of
  a mark, inside the photograph and past its edge, and of a tip, at zoom 1 and
  under a zoom and a pan with *Edge vertex annotations* off, each one version
  that an undo takes back; a tip released on its vertex, selected and not;
  what is drawn while a handle is held and after Escape; a mark drag, a tip drag
  and a click abandoned by selecting another image and by a frame without the
  photograph, and the drags carried on through a second pass, a resize and a
  photograph read again; a mark taken before a tip, a
  tip before a line, and the tip reached by zooming in; coincident vertices with
  and without a selected one; a view-only bench; a vertex or an image that
  changed during the drag; the selected vertex's larger mark and its tick's
  length; no text beside the pointer while a mark or a tip is held or the menu
  is open, and the tooltip back once Escape or another photograph abandons the
  press; and *Remove Vertex* in the menu, where it is and is not, its click, and
  its refusal.
- **The signs of vertices in another image** (`image_detail/edges/tests/signs.rs`):
  which vertices have one and where at two zoom levels; each sign whole inside
  the panel and off the other; the hover text, the pointer, a click, a drag and
  a Ctrl press on one, of the item and of a stored edge.
- **Projected vertices** (`image_detail/edges/tests/projected.rs`): which are drawn
  of the item and of a stored edge, in an image with some of its vertices and with
  none; each where the image's camera sees its position, one at infinity included,
  and none without a pose; the ring, its opacity and its larger size when selected;
  the signs that are left; a click, a double-click, a drag and the hover text; a
  press near a vertex of the image; the line to a vertex being dragged; *Move Vertex
  to This Image*, its step, and where it is greyed or absent; and the projection
  made once for each image and version, and again for another pose or camera.
  `image_detail/edges/projected/tests.rs` compares the lines with each place on them
  projected on its own, through a fisheye lens, a rolling shutter and a pinhole, cut
  off at the border, behind the camera and where a fisheye's model folds back, close
  by the camera, to infinity and across a panorama's seam. `dock/tests.rs` covers the
  image that stays selected, and `image_detail/new_vertex/tests.rs` the line to a new
  vertex.
- **Adding vertices** (`image_detail/new_vertex/tests.rs`): an edge drawn from
  the menu's entry at two zoom levels with the photograph panned, its pixels,
  tangents and flags; the first vertex dragged from its mark and from elsewhere,
  and a click and a short drag that add none; the vertex as drawn before the
  press and while it is held; a press on a mark, a tip, a line and a
  measurement; a click inside and just outside the last vertex's mark, selected
  and not, at three zoom levels; the presses that are not the tool's; the press
  that closes a menu
  and a double-click; a press given up when adding goes off or another
  photograph is drawn; an edge drawn over two photographs, committed, saved and
  read back; a busy node; and the hint's height at every panel width from the
  start of an edge into a second photograph.
  `bench/annotation/adding/tests.rs` covers one version and one undo for each
  vertex, Auto-Commit, everything that turns adding off, and what Escape is left
  to; `viewer_3d/brush/tests.rs` covers Escape during an eraser stroke.
  `ui_basic` draws an edge of three vertices in a window.
- **Switching a vertex's image** (`annotation_view/tests/edge.rs`): the popup from the
  button and the menu, a click on a row asking for core's vertex there and one outside
  for nothing, a row with no direction that takes no click, and the greying.
  `measurement_endpoint/tests/moved_vertex.rs` compares the offers with the line
  projected into each photograph, `dock/tests.rs` covers the step with its label,
  undo and Auto-Commit, and `mcp/tests/annotations/edge.rs` the tool.
- **The side controls and *Add vertices*** (`annotation_view/tests/edge.rs`): a row's
  toggles, above; *Sides to All Vertices* in a row's menu, on its text and its crop,
  with another vertex selected, its greying, and no menu on a stored edge's row; its
  button on the selected vertex's row alone, which changes no row's height, its two
  reasons, and a double-click on a row there, which looks through the image and does not
  press it, and one on the button that looks through nothing; where
  the panel has *Add vertices* and where not, its greying and that it is not greyed
  while it is on; the panel and the *Edit* box while a new edge has no vertex; the next
  vertex's toggles, whose flags they start from and that a click makes no step.
  `annotation_view/tests/layout.rs` covers them at every width,
  `bench/annotation/adding/tests.rs` the panels they raise and a new edge started with
  the toggle, and `dock/tests.rs` the gestures reaching their steps.
- **The double-click's effect** (`app/tests.rs`): it selects the measurement,
  opens the panel, never over the Scene tree, and frames the finite endpoints
  without turning, both inside the middle half; one finite endpoint keeps the
  orbit distance; a row past the rows moves nothing. The framing itself (`viewer_3d/framing/tests.rs`):
  every point inside the middle fraction, one on its edge, the orientation
  kept; and nothing moves while a camera is held for Move Camera
  (`camera_lock/tests.rs`).
- **The panel** (`annotation_view/tests.rs`, whole headless egui frames): the
  empty state and its links; the header, both blocks and the result's numbers;
  the result block's scene-unit, at-infinity and refused cases; a stored
  measurement with no stated distance, whose header says *No stated
  distance* and whose result is the reconstructed distance alone with a unit
  and without one, and one with an endpoint not placed, whose block and
  result say so; a refused endpoint's sentence; a block's click,
  double-click, hover and right-click.
  (`dock/tests.rs`): a double-click's camera view is the one
  `look_through_toward_feature` gives the endpoint's pixel.
- **The crops** (`annotation_view/tests/crops.rs`): the two endpoints' crops
  and hover views, read from photographs on disk with a cache budget and
  with one that keeps nothing, equal the crops the whole pyramid gives; until
  they are drawn each says *loading…*, each photograph is asked for once
  over three frames, nothing is decoded on the GUI thread, and a crop and a
  hover view that need different tiles take no more reads than one render
  does; a photograph that cannot be read gives *no crop*, and the crop is
  drawn on the frame after the photograph lands in the cache; and crops
  whose out-of-core photographs wait for their mipmaps, under a budget
  smaller than a photograph and one of 0, each draw a spinner with
  *Building mipmap…*, ask for no photograph tile and queue each photograph
  once, and once *Build mipmaps* has made the mipmaps are cut with a few
  reads, after which the frames ask for nothing and repaint no more.
- **The tools** (`mcp/tests/annotations/distance.rs`): `get_scene`'s counts,
  `list_annotations`' rows and results, `get_annotation`'s resolutions,
  refusal and median line, an index past the rows refused with the count, and
  `select_annotation` with and without an endpoint.
- **Undo and redo** (`bench/annotation/distance/tests.rs`, `annotations/distance/tests.rs`):
  the selection carried back onto its own measurement by an undo of a
  measurement delete and of an image delete, and down again by the redo; a
  redo that drops the selected row clearing it.
- **The save** (`state/save/tests.rs`): a save after a delete and an
  appending commit writes the value's own rows, read back from the file.
- **The bench** (`bench/annotation/distance/tests.rs`): a put copies the row and
  focuses the item, selecting its row and leaving the point selection; a
  second put focuses the same item with no version; a point selection keeps a
  focused measurement and another measurement's unfocuses it; Track View's and
  Annotation View's labels each name their own kind; the *Edit* box's put,
  focus, unfocus and refusal; the origin following a measurement delete, its
  undo and redo, and a deleted origin's commit appending; the origin and the
  endpoints following an image delete; a commit replacing the row with the
  base shared, the node dirty and the row selected, and its undo; a commit that
  changes nothing; the commit refusal matching the button's; a view-only bench
  taking a measurement, renaming and discarding it, and refusing its commit;
  an item endpoint's click; a Bench row's double-click raising the item's
  panel beside the Scene tree, never over it.
- **The edited mode** (`annotation_view/tests.rs`): ticking the box asks for
  the put; the toolbar, the header and the live readings, which follow a step
  on the item while the stored row's do not; an unplaced endpoint's block and
  the result's line, *Commit* left enabled for it, the reconstructed distance
  alone for an item with no stated distance, and *Commit* greyed with the
  refusal for an empty label; the label field
  committing on Enter and taking a paste on one line and whole, the stated
  distance field when it loses focus, Escape
  putting a field back, a field left unchanged asking for nothing, and the
  fields greyed while a task holds the node; and an empty field taking typing
  and committing it on Enter while the window lacks the operating system's
  focus. (`dock/tests.rs`): a committed field reaching its step, and a
  refused one writing a failed row.
- **The layout** (`annotation_view/tests.rs`): at the width the panel has in
  the default layout of a 1280 x 720 window the blocks are one above the
  other, inside the panel and not overlapping, in both modes, and side by side
  where the panel is wide. (`annotation_view/tests/layout.rs`): drawn in a
  scroll area that scrolls both ways, with the tab body's margin, as
  egui_dock draws a tab body, at 200, 272, 428, 500 and 900 points, with long
  image names and a long node label, no widget reaches past the panel's right
  edge, neither pixel field of a block is squeezed narrower than the other,
  two pixel fields on one line are level, and the blocks stack below two
  blocks' width and sit side by side above it: read-only with nothing
  selected and with a measurement selected, edited with both endpoints
  placed, and a new item with endpoint B not placed. The same holds on the
  first frame at each width after frames at 900 points (or 200, for a width
  where the blocks sit side by side), read only and edited.
- **Switching an endpoint's image** (`annotation_view/tests.rs`): no button
  on a stored measurement; the button enabled for an endpoint that resolves
  and greyed with its sentence for one refused, one not placed, and while a
  task holds the node; a right-click selecting nothing and opening the menu,
  whose entry opens the popup; the button opening it too; a row's heading,
  readings and mark; a click on a row asking for the switch once and closing
  the popup. (`dock/tests.rs`): a row reaching its step.
  (`bench/annotation/distance/tests.rs`): the step's label, its undo and redo, the
  point and texel kept, the stored row and the dirty flag left alone, the
  no-effect row, the labels of a pixel set outright and of an endpoint placed,
  and the refusals.
- **The label and the stated distance** (`bench/annotation/distance/tests.rs`): each
  step's label in the Edit History, the stored row and the dirty flag left
  alone, the item's ID kept, undo and redo; a bare number in the file's unit,
  in feet, and in metres with no unit; the no-effect row; text that does not
  read, an unknown unit and a value that is not positive refused in core's
  sentence; a label the file does not store refused in core's sentence; both
  refused while busy, on a view-only bench, and for a track.
- **The bench tools** (`mcp/tests/annotations/distance.rs`): `put_annotation_on_bench`
  once and twice, the second's `report` naming the item, `get_bench` listing
  the item, a track tool refusing it; `set_bench_annotation_label` and its
  no-effect answer; `set_bench_stated_distance` with text, a JSON number
  and a refused value;
  `get_annotation` with an item; `delete_annotation` and
  `commit_bench_annotation`'s no-effect and appending commits; a track tool
  naming a measurement item saying what it is;
  `get_distance_endpoint_views`' offers and `set_bench_distance_endpoint`
  moving the endpoint to one, onto the same point, with their refusals;
  `get_point_reference_pixel` by index and by id, the endpoint set there
  resolving to the point, and its two refusals.
- **Setting an endpoint by hand** (`annotation_view/tests.rs`): a pixel field
  committing on Enter as one step that sets the image and the pixel, and once;
  a field committing when it loses focus; Escape putting it back; moving from
  `x` to `y` committing the `x` once; text that is not a number refused; the
  drop-down listing the images, picking another setting it with the pixel kept
  and picking the one held asking for nothing; the drop-down and the fields
  greyed while a task holds the node. (`dock/tests.rs`): a set reaching its
  step, a pixel outside the image a failed row in the format's sentence, and a
  refused number a failed row. (`image_detail/tests.rs`): *Set Endpoint A
  Here* and *Set Endpoint B Here* absent with no measurement item focused,
  drawn after the bench entries with one, and greyed with the dock's sentence.
  (`viewer_3d/tests.rs`): the right-click on a point offering the two entries
  after the point's own with a measurement item focused, and not without; an
  entry reporting its endpoint and point; both greyed, asking for nothing, on a point with no reference
  pixel; each entry setting its endpoint to the pixel that shows the spot
  right-clicked under a display transform, resolving back to the point at that
  texel. (`bench/annotation/distance/tests.rs`): *Set Endpoint B Here* moving B to the
  reference pixel in one step that selects the point, keeps the item focused
  and leaves the node clean; *Set Endpoint A Here* placing an
  endpoint not placed; a point with no reference pixel a failed row; the
  target absent with nothing or a track focused, and its refusals on another
  node, while busy and on a view-only bench.
- **Creating a measurement** (`bench/annotation/distance/tests.rs`): *New Measurement
  from Here* in Image Detail as one version labelled by where it starts,
  endpoint A alone, the item focused with no origin, the selected measurement
  cleared, the node clean, Annotation View raised, a second at the same
  rounded pixel taking the collision suffix with a track focused, and its
  undo; the raise never over Image Detail or the 3D view where the panel is a
  tab behind it; the 3D view's start at a point's reference pixel, and a point
  with none a failed row with no version; the refusals while busy, on a
  view-only bench and of a pixel outside the image, the node's before the
  point's; its own label `measurement 1`, and `measurement 2` for a second;
  and *Commit* appending a row with endpoint B and the distance absent, and
  appending one with both given, with its undo. (`image_detail/tests.rs`): the
  entry after the bench entries and before *Set Endpoint A Here*, offered
  with nothing focused and greyed while busy and on a view-only bench.
  (`viewer_3d/tests.rs`): the entry after the point's own, a click reporting
  the gesture, and greyed, asking for nothing, on a point with no reference
  pixel and on a busy node; the texel of the spot right-clicked recorded on
  the frame the menu opens, carried by the entry chosen after the pointer has
  moved, and the measurement started at the pixel that shows it, resolving
  back to the point at that texel under a display transform; the texel read
  where the right-click landed though the pointer moved on before the pick
  at the click's pixel came back; the point's
  centre taken past the square's edge, in the Dots style and at zero patch
  opacity, and the texel read at the patch size drawn.
  (`annotation_view/tests.rs`): the new item's unplaced block with its
  instructions, the empty header fields, the result's line and *Commit*'s
  refusal following B and the distance; and a pixel field wide enough for
  `117.847664`. (`mcp/tests/annotations/distance.rs`):
  `create_bench_distance` starting an item, focused with no panel raised,
  that the other tools finish and commit as a new row, and its refusal of a
  pixel outside the image.
- **The reference pixel and the spot** (`annotations/distance/tests.rs`): the
  keypoint of the reference observation in its own image, which resolves alone
  to texel `(0, 0)` of the point's patch; and the three refusals, with no
  column at all counted as no reference observation. The texel a ray meets on
  a tilted square at any drawn size; none off the square, from behind, away
  from it, at infinity, under the grazing bar and on degenerate input; the
  texel a ray meets on a drawn measured surface at either drawn size, away from
  the flat square's, and none through a hole in it; the texel on a steep rise
  of a drawn surface seen from below the patch's plane; the
  spot's pixel resolving to its point at its texel, and the reference pixel
  where the texel's place is off the reference image, on a square facing away
  from its camera, and outside the square, with the three refusals kept.
- **Auto-Commit** (`bench/annotation/distance/tests.rs`): the box ticked at launch;
  with it ticked, the label, the stated distance and an endpoint each
  committed with the step as one version labelled with both, one `Edit` row,
  the node dirty and the row selected, one undo taking back the item and the
  row together and a redo putting back both; *New Measurement from Here*
  appending its row in the same version, which the next step replaces, and its
  undo; with it cleared, a step a bench version with its `Bench` row and the
  node clean; a tick writing its `Display` row and committing what the item
  holds, the same value writing none, and a tick over an item its row holds
  committing nothing; a commit refused by an open camera model proposal
  leaving the step on the bench alone, a step that brings the item back to its
  row then pushed alone and naming the row, and the next step committing once
  the proposal is cancelled; and a step adding a deleted row back, then a discard
  leaving it. (`annotation_view/tests.rs`): the toolbar with the box ticked
  and no *Commit* while the row holds the item, a click on the box asking to
  clear it, *Commit* back with it cleared, and a refused commit's greyed
  *Commit* and line. (`mcp/tests/annotations/distance.rs`):
  `get_annotation_auto_commit` reading it ticked, the step tools'
  `auto_commit` and `committed` ticked and cleared, `set_annotation_auto_commit`
  committing what the item holds on a tick, `create_bench_distance`'s
  appended row, and `commit_refused` under an open proposal. The same for an
  annotation item is in `bench/annotation/tests.rs`,
  `annotation_view/tests/edge.rs` and `mcp/tests/annotations/edge.rs`
  ([bench.md](bench.md) § "Testing").
- **`ui_basic`**: the panel opens from the Panels menu; a double-click on a
  distance's row puts the measurement on the bench and raises Annotation
  View on the item, with *Auto-Commit* ticked, no *Commit*, and its image
  drop-down and pixel fields, and after its row is deleted *Commit* is offered
  and a click on it adds it back as a new row, on a measured copy of the seoul
  bull ground truth; an endpoint switched to another photograph through
  *Switch image…* and its popup, committed into its row in the same version;
  *Set Endpoint B Here* chosen from a right-click on the photograph in Image
  Detail, moving endpoint B of the item and its row to that photograph at the
  pixel clicked; and a measurement made from Image Detail's menu, *New
  Measurement from Here* adding a third row and raising Annotation View on an
  item whose block for B says how to place it, *Set Endpoint B Here* on
  another photograph, and a distance typed into its field and Enter, each
  written into that row.
- **Drawing** (`measurement_marks/tests.rs`): with the option off only the
  selected measurement, with it on every one, the selected one wider and the
  others dimmer; a hidden reconstruction none either way, and the focused item
  whatever the eye; each endpoint's place, finite through the display
  transform, at infinity or refused; the item in the bench's colour with its
  one endpoint, its marks handles and the selected endpoint's larger; a tinted
  node's tint; the segment test, the indicator's place, the hit test taking
  marks before lines, and what a click on each target asks for.
  (`viewer_3d/measurements/tests.rs`, whole headless frames): the marks and the
  line where the camera projects the endpoints through a display transform; a
  refused endpoint and one at infinity drawing nothing; the hover text and
  cursor on a mark and on the line; a click on a mark, on the line and a
  double-click asking for their gestures and no pick (G7), while the same click
  off them picks; a drag from a mark orbiting nothing while one off it orbits;
  the indicator absent while the endpoints or only the line are in view, and
  pointing right, left, down, up and, for a midpoint behind the eye, the way to
  turn; a click on it framing both endpoints inside the view with the
  orientation kept; the option and a hidden node; a line with one end behind
  the eye clipped, the end in front keeping its mark; the instances the frame
  builds for the pass: the halos of the line and of each ring, then the line
  and each ring, then each dot, at the endpoints themselves, each ring and dot
  one instance with its radius in points whatever the distance and the
  selected ring 1.6 times larger, the colours and widths in points, every piece
  held behind the scene and pulled toward the eye; every halo before every
  stroke and every dot last across the measurements of *Show all*, with its
  emphasis and dimming; every line and its halo inset at each end by the
  radius and half the stroke of the ring there, the selected endpoint's larger
  ring and the emphasised stroke included, and no other piece inset; the
  item's violet; none for a refused endpoint or one
  at infinity, and a line with one end behind the eye handed to the pass
  whole; the pull a frame hands the pass equal to `toward_eye_fraction` of its
  camera and panel, which is the same number of points at any field of view
  and panel height, with its pixels per point; the instances built once and
  not again for a camera move, a field of view or a panel size, and once more
  for each change of their key (the item focused, a step on it, an undo,
  another measurement or an endpoint selected, *Show all* toggled, the node
  hidden and shown, its display transform changed, and its tint); and a thousand measurements with *Show all*
  on orbited with nothing built or handed to the upload.
  (`scene_renderer/bench_track/tests.rs`): the figure's segments fading while
  the measurements' instances hold at `BEHIND_OPACITY`, their upload, the
  camera block carrying the projection, the pixels per point and the pull,
  and the pass with both drawn validated on a headless device, a segment, a
  ring and a disc into the measurements' own layer; the layer's one format and
  its clear, and a translucent colour composited as egui painted it on an sRGB
  or an encoded surface.
  (`image_detail/measurements/tests.rs`):
  the marks at the endpoint pixels, a line only where both are in the image,
  the refused endpoint's warning colour; the hover, a click selecting no
  feature's point under the mark while the same click with nothing drawn does,
  a double-click and a click on the line; a handle drag asking once for the
  pixel under the release, which the step makes one version, without a pan;
  Escape abandoning a held handle with no step, and another image selected
  while it is held doing the same, and a frame with no image selected, with
  another reconstruction's image loading or without the panel, and the image
  deleted or sorted to another index; the drag carried on through a second pass,
  a resize and a photograph read again; no text beside the pointer while a
  handle is held; a measurement with
  mismatched columns and a pixel that is not a number drawn without a panic,
  that pixel with no mark and no line;
  no handle on a view-only bench; the indicator pointing to the endpoints
  outside the view and a click centring them at the same zoom.
  (`mcp/tests/display.rs`): each view's `show_all_measurements` over its own
  tool, recording its own row. (`annotation_view/tests.rs`): the panel and the
  drawing reading one cached resolution of the focused item, and a step on it
  one more.
- **`ui_basic`, drawing**: on the measured copy, endpoint A of the focused item
  dragged in Image Detail moves to the pixel under the release in one version,
  and Image Detail's *Show all measurements*, *Show all edges* and *Edge vertex
  annotations* checkboxes each switch their option, as do *Show all edges* and *Edge vertex
  annotations* in the 3D view's HUD.
- **The script** (`tests/test_add_artificial_measurements.py`): every case
  with its known scale read back through the resolver, the copy without a
  unit, the recorded workspace, and a path under `test-data/` refused with
  nothing written.

## Non-goals

The 3D position, point and texel of an endpoint or an edge's vertex are never set
directly: they always follow from its image and pixel, so the 3D view draws no
handle.
