# A reconstruction as a value: the image set and the point set

A Structure-from-Motion result in memory is two different kinds of thing bundled
into one: a list of photographs with the camera poses and lens models that place
them in the world, and a cloud of 3D points with the record of which photograph
saw each point at which pixel. Almost every operation touches one kind and not
the other. Dropping a photograph, moving a pose, or refitting a lens rewrites the
first; deleting a point, adding an observation to a track, or adjusting a point's
position rewrites the second. This spec describes how that division is expressed
in the type every pipeline in this repository passes around, so that an operation
can name the half it works on, and so that two reconstructions that agree on the
expensive parts can share them instead of copying. It then describes the
**edited** form of that value, a shared immutable base plus the handful of point
edits made on top of it, which is what makes an edit that changes one track cost
the size of that track rather than the size of the reconstruction.

The type is `SfmrReconstruction`, the in-memory form of a `.sfmr` file. It holds
three things about the file itself (where the workspace is, the metadata, the
content hashes) and then two owned halves: an **image set** and a **point set**.
It is a plain value with no interior identity: cloning it gives an independent
reconstruction, and an operation that changes one is written as a function from a
reconstruction to a reconstruction rather than as a mutation of a shared object.
Two columns dominate its memory by an order of magnitude, the per-image
thumbnails and the per-point patch bitmaps, and those two sit behind a shared
pointer so that a clone which does not change them costs nothing for them.

## Rust API

The three types live in
[data.rs](../../../crates/sfmtool-core/src/reconstruction/data.rs) and its two
children [image_set.rs](../../../crates/sfmtool-core/src/reconstruction/data/image_set.rs)
and [point_set.rs](../../../crates/sfmtool-core/src/reconstruction/data/point_set.rs),
re-exported as `sfmtool_core::{SfmrReconstruction, ImageSet, PointSet}`. The
reconstruction reaches Python as `sfmtool.reconstruction.SfmrReconstruction`,
which exposes columns and never the struct layout, so the split is invisible
there.

```rust
pub struct SfmrReconstruction {
    pub workspace_dir: PathBuf,
    pub metadata: SfmrMetadata,
    pub content_hash: ContentHash,
    pub image_set: ImageSet,
    pub point_set: PointSet,
}

pub struct ImageSet {
    pub cameras: Vec<CameraIntrinsics>,
    pub per_image_adjustments: Vec<PerImageAdjustments>, // per camera; empty = none varies
    pub images: Vec<SfmrImage>, // each carries its own intrinsic_adjustment and readings
    pub thumbnails_y_x_rgb: Option<Arc<Array4<u8>>>,
    pub image_to_gray: Option<ImageToGray>, // the conversion the images' readings were taken through
    pub depth_statistics: DepthStatistics,
    pub depth_histogram_counts: Vec<Vec<u32>>,
    pub rig_frame_data: Option<RigFrameData>,
}

pub struct PointSet {
    pub points: Vec<Point3D>,
    pub tracks: Vec<TrackObservation>,
    pub observation_counts: Vec<u32>,
    pub observations: ObservationSource, // how each observation is identified
    pub keypoints_xy: Option<Array2<f32>>, // per observation, its pixel
    pub patch_u_halfvec_xyz: Option<Array2<f32>>,
    pub patch_v_halfvec_xyz: Option<Array2<f32>>,
    pub patch_bitmaps_y_x_rgba: Option<Arc<Array4<u8>>>,
    pub patch_bitmaps_for_display: bool,
    pub has_normals: bool,
    pub normal_confidence: Option<Vec<u8>>,
    pub point_constraints: Option<PointConstraintColumns>,
    pub observation_confidence: Option<Vec<u8>>,
    pub observation_readings: Option<ObservationReadings>, // per observation, its render's readings
    pub reference_observations: Option<Vec<i32>>, // per point, within its track; -1 none
    pub display_only_references: Option<Vec<bool>>, // picks only the display render made
    pub patch_surface: Option<Arc<PatchSurfaceColumns>>, // heights per point, visibility bits per observation
    pub view_direction_terms: Option<Vec<Option<[f32; 3]>>>, // per point, its view-direction coefficients
    // Derived from the fields above and the image count.
    pub observation_offsets: Vec<usize>,
    pub image_feature_to_point: Vec<HashMap<u32, u32>>,
    pub max_track_feature_index: Vec<u32>,
    pub infinity_point_count: usize,
}

impl PointSet {
    pub fn point_count(&self) -> usize;
    pub fn observation_count(&self) -> usize;
    // `None` for an index not below `point_count()`; `observation_row` too.
    pub fn observations_for_point(&self, point_idx: usize) -> Option<&[TrackObservation]>;
    // The reference observations of a set built by selecting points and
    // observation rows of this one, each index moved with its observation;
    // a row past the points or the tracks is a `PointSetRowError`.
    pub fn select_reference_observations(&self, point_rows: &[usize],
        observation_rows: &[usize]) -> Result<Option<Vec<i32>>, PointSetRowError>;
    pub fn select_display_only_references(&self, point_rows: &[usize])
        -> Result<Option<Vec<bool>>, PointSetRowError>;
    pub fn reference_observation_row(&self, point: usize) -> Option<usize>;
    pub fn observation_row(&self, image_index: usize, point_index: u32, feature_index: u32)
        -> Option<usize>;
    pub fn feature_indexes(&self) -> Option<&[u32]>;
    pub fn keypoints_xy(&self) -> Option<&Array2<f32>>;
    pub fn rebuild_derived_fields(&mut self, image_count: usize);
    pub fn validate_track_image_indexes(&self, image_count: usize) -> Result<(), String>;
    pub fn validate_track_points(&self) -> Result<(), String>;
    pub fn validate_observation_columns(&self, image_count: usize) -> Result<(), String>;
}

impl ImageSet {
    pub fn image_count(&self) -> usize;
    pub fn camera_count(&self) -> usize;
    // The camera with the image's intrinsic adjustment applied, borrowed when
    // the adjustment is zero.
    pub fn image_intrinsics(&self, image_index: usize) -> Cow<'_, CameraIntrinsics>;
    // `image_intrinsics` of every image, in image order.
    pub fn all_image_intrinsics(&self) -> Vec<Cow<'_, CameraIntrinsics>>;
    // Every image's intrinsics as a camera list and a per-image index into it.
    pub fn image_intrinsics_list(&self) -> ImageIntrinsicsList<'_>;
    pub fn camera_per_image_adjustments(&self, camera_index: usize) -> PerImageAdjustments;
}
```

Every consumer in `sfmtool-core` that projects through one image, casts a ray
from one, or reads its focal reads `image_intrinsics`: the reprojection errors
and the reprojection noise, triangulation and the bundle adjustment's
re-estimation, resection, Add Image to Tracks, the bench, the patch renders and
affine shapes, the point-or-bearing test and its analyses, the outermost
keypoint, moving a camera and the web export. A loop over the observations of
many images reads `all_image_intrinsics`, built once, so an adjusted camera is
built once per image rather than once per observation; a routine that takes a
camera list and a per-image camera column, such as the batch triangulation,
takes `image_intrinsics_list`, the cameras followed by one adjusted copy per
image whose adjustment is not zero
([`ImageIntrinsicsList`](../../../crates/sfmtool-core/src/camera/intrinsics.rs)).
With every adjustment zero, each of these borrows the cameras and reads exactly
what it read before adjustments existed. The camera column and `cameras`
indexed by it remain for what means the shared camera: which camera an image
belongs to, the lens a bundle adjustment releases, and the lens a model switch
refits. SfM Explorer reads each image's intrinsics wherever it draws or
measures one image ([../../gui/camera-views.md](../../gui/camera-views.md)), and
so does the Python package, through the binding's `image_intrinsics(i)`. A
`.sfmr` file stores the adjustments, and `load` and `save` read and write them
as held.

The binding exposes the stored values as `focal_adjustments`,
`principal_point_adjustments_xy` and `per_image_adjustments`, in the form
`read_sfmr` gives them (a column is `None` when no camera varies its parameter
and every value is zero), and `clone_with_changes` takes the same three keys.
A Python routine that rebuilds the image set from parts, such as a merge,
passes them, since an image otherwise keeps the adjustment at its index.
`CameraIntrinsics.with_adjustment(focal, principal_point, radial_bspline,
rolling_shutter, rolling_shutter_scanlines)` applies one to a camera.

`per_image_adjustments` is addressed by camera index, like `cameras`, and an
edit that adds or removes cameras keeps the two in step. An image's intrinsic
adjustment travels on its `SfmrImage`, so every edit that reorders, filters or
copies images carries it without a step of its own; see
[sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional).
Its image readings travel the same way, as `SfmrImage::readings`, an
`ImageReadings` or `None`, under the one `ImageSet::image_to_gray`; a value a
solve or an import built may hold none, and
`SfmrReconstruction::save(path, progress)` gathers the rows it lacks through its
`progress` (`SfmrReconstruction::gather_image_readings`, or
`fill_image_readings(progress)` to keep them in the value; see
[sfmr-file-format.md § Where a writer gets the values](../../formats/sfmr-file-format.md#where-a-writer-gets-the-values)).
An image of an `SFMTOOL_PINHOLE` camera may also carry a radial correction and
rolling-shutter rates, held on its `IntrinsicAdjustment` as
`radial_bspline` and `rolling_shutter`, and `image_intrinsics(i)` reads it
through both
([../camera/sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)).
`PerImageAdjustments` holds the camera's flags for them, `radial_bspline` and
`rolling_shutter`, and its `rolling_shutter_scanlines` setting, which
`ImageSet::rolling_shutter_scanlines()` lists per camera; a camera with only a
scanlines setting keeps an entry. `from_sfmr_data` reads all of them and
refuses an image whose adjustment its camera cannot take (non-zero rates on a
model other than `SFMTOOL_PINHOLE`, for example), and `to_sfmr_data` writes
them. SfM Explorer and the Python package read both, and `load` and `save`
read and write them as held
([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).
The binding's `SfmrReconstruction` exposes them as
`radial_bspline_adjustments`, `rolling_shutter_rates_xyz` and
`rolling_shutter_scanlines`, and `CameraIntrinsics.with_adjustment` takes
`radial_bspline`, `rolling_shutter` and `rolling_shutter_scanlines`, refusing
with `ValueError` an adjustment the camera cannot take, a radial coefficient
or a rate that is not finite included, as `from_dict` and pickling refuse a
rate that is not finite. `clone_with_changes` takes the same three keys and
the two names in `per_image_adjustments`; it keeps every camera's scanlines
setting by index unless `rolling_shutter_scanlines` is passed, an empty flag
list included, so a routine that rebuilds the cameras, such as a merge, passes
it. It refuses, naming the image, a result in which an image's adjustment is
one its camera cannot take (`ImageSet::check_image_intrinsics`), such as after
its `cameras` or `camera_indexes` move an image with rates onto a camera of
another model or one with no scanlines setting. The bundle adjustment
releases both per camera, chooses the rates' scanlines and writes the chosen
setting into the camera, from Rust and from
`EditedReconstruction.bundle_adjust`
([bundle-adjust.md § The rolling-shutter
scanlines](bundle-adjust.md#the-rolling-shutter-scanlines)), and so do the
viewer's Bundle Adjust dialog
([../../gui/edits/bundle-adjust.md § The
dialog](../../gui/edits/bundle-adjust.md#the-dialog)), the MCP `bundle_adjust`
tool and `sfm xform --bundle-adjust`
([../../cli/reconstruction/xform/xform-command.md § Per-image
releases](../../cli/reconstruction/xform/xform-command.md#per-image-releases)),
which call it.

`SfmrReconstruction` keeps a forwarding method for each of the reads a caller
makes most often, so `recon.point_count()`, `recon.image_count()`,
`recon.observations_for_point(p)`, `recon.keypoints_xy()` and
`recon.rebuild_derived_fields()` mean what they have always meant and a caller
that only wants a count does not have to know which half answers it.

### Why it is shaped this way

**Two owned structs rather than two `Arc`s.** A reconstruction is a value, and
the halves are parts of that value, not separately shared objects. Putting the
whole image set behind a pointer would make two reconstructions able to observe
each other's edits, which is exactly what the value model is for avoiding. The
sharing this design does want is narrower than a half: it is the two heavy
columns, and it is expressed at those two fields.

**The split is by what an index means, not by what an algorithm wants.**
Everything in the image set is addressed by image index or reached from one
(`cameras` through `SfmrImage::camera_index`, `rig_frame_data` through the frame
grouping). Everything in the point set is addressed by point index or by
observation row. That rule decides every field without a judgement call, and it
is why a per-point algorithm can take a `&PointSet` and an image count rather
than the whole reconstruction: an addition set of points that shares an image
set is then the same type as the base's point side.

**The two heavy columns are shared, and shared is not copy-on-write.** On the
largest real reconstruction measured (530 674 points, 8.1 million observations,
500 images, 24 px patch bitmaps) the whole value is 1 354 MB, of which the
thumbnails and patch bitmaps are 1 189 MB, and a full clone costs 355 ms against
32 ms for a clone without them. `Option<Arc<Array4<u8>>>` for both lets a
producer that does not change them hand the new value its input's pointer.
Nothing is ever written through either pointer: a producer that changes the
bitmaps builds a new array and wraps it (see "The sharing rule" below).

**Both heavy columns are optional, and a load never fills one in.** A file may
carry no thumbnails and no patch bitmaps, and the value then
holds `None`. Presence is a property of the value, carried from load to save
unchanged unless an operation changes it deliberately: a reader that synthesised
a column on load would have the next save write it, and a file dropped to a few
tens of kilobytes would come back at its full size the first time anything
touched it. `subset_by_image_indices` builds a column of the kept rows when its
input has one and keeps `None` otherwise; every other edit shares the input's
`Option<Arc>`. The demo reconstruction carries none, since it has no
photographs and a zero column would be the placeholder rows the format forbids.

**A bitmap column rendered for display is marked so, and never saved.**
`PointSet::patch_bitmaps_for_display` says the column was rendered to be drawn
rather than read or computed as part of the reconstruction: the viewer's open
renders the column of a file that carries none and sets it, so the bench, the
edits and the panels read it as they would a file's own. A marked column is
**left out of what `to_sfmr_data` emits**, and so out of every save and every
content hash (`content_xxh128` runs the writer over `to_sfmr_data`): the value
keeps the identity of the file it was read from, and a save writes the columns
that file had. The open renders each point from the reference observation
the file stores for it, so `reference_observations` keeps the file's column
for those points. A point the file stores at `-1` gets the display render's
own pick, which goes into `reference_observations` so the bench and Track View
mark the row the display bitmap is the tile of, and is marked in
`display_only_references` (`Some` only beside a marked column). A display pick
is shown and never saved, as the display bitmaps are not:
`PointSet::saved_reference_observations`, which `to_sfmr_data` writes, gives
`-1` for each marked row, and `PointSet::drop_patch_bitmaps` drops the bitmap column
and resets the marked rows to `-1`. Every pass that drops or reorders points
selects the marks in lockstep with the points
(`PointSet::select_display_only_references`); a point an edit adds, such as a
bench commit, is unmarked, so its reference is saved as the point's own.
`validate_point_columns` checks each reference's range and refuses the
reference column without patch frames; it accepts references without a bitmap
column, since a reference names the observation a bitmap is, or is to be,
rendered from
([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) §
"9. Tracks"). Every pass that selects or reorders the column's rows
(`filter_points_by_mask`, `subset_by_image_indices`, the similarity transform,
the materialisation, the prune) carries the mark with them; a producer that
builds a new column clears it, as `clone_with_changes(patch_bitmaps=...)` does.

**The derived indexes belong to the point set even though two of them are sized
by the image count.** `observation_offsets`, `image_feature_to_point`,
`max_track_feature_index` and `infinity_point_count` are all a function of the
tracks and the points; the image count only says how long two of the vectors are.
So `PointSet::rebuild_derived_fields` takes the count as an argument, and
`SfmrReconstruction::rebuild_derived_fields` supplies it from the image set.

### Example

```rust
use sfmtool_core::SfmrReconstruction;

let recon = SfmrReconstruction::load(path)?;

// Counts and per-point reads, through the forwarding methods.
println!("{} images, {} points", recon.image_count(), recon.point_count());
for obs in recon.observations_for_point(0).unwrap_or_default() {
    println!("image {} sees point 0", obs.image_index);
}

// Naming the half when an operation belongs to one of them.
let pose = &recon.image_set.images[0];
let colour = recon.point_set.points[0].color;

// A point-side edit, with the derived indexes restored afterwards.
let mut edited = recon.clone_for_edit(); // shares the thumbnails and bitmaps,
                                         // and drops the file's hashes
edited.point_set.points.truncate(100);
edited.point_set.observation_counts.truncate(100);
edited.point_set.tracks.retain(|t| t.point_index < 100);
edited.rebuild_derived_fields();
```

## The overlay: a base plus its edits

A reconstruction the viewer targets is up to a million points and ten million
track observations, stored as sorted columns with a prefix-sum index. The tracks
are sorted by point then image, so adding one observation to one track is an
insertion in the middle of a ten-million-row column, and a value that is a plain
clone pays the whole column for it. An `EditedReconstruction` is that value in
two parts instead: an immutable base, and the small set of edits made on it.

- **The base** is a shared `SfmrReconstruction` behind an `Arc`. It is what was
  loaded, or the last materialisation. Every version in a run of edits shares
  it, and nothing is ever written through it.
- **The deleted set** is which indexes are gone, as a hash set. A set rather
  than a mask over the base: the overlay exists for individual point edits, so
  it holds a handful of indexes against a million-point base and its size is the
  size of the edit.
- **The additions** are the points this version holds and the base does not, as
  a `PointSet` of their own with exactly the base's columns, whose observations
  index the base's image set. The one exception is the observation readings
  ([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) §
  "Observation readings"), which a record may leave out and may bring to a
  base without them: a record without them adds rows with nothing measured, and a
  record that brings measured rows to a base without them gives the
  materialised value the columns, the base's rows not measured, under the
  options the record states it read them under (`PointRecord::reading_options`);
  a record whose options differ from the column's adds rows with nothing
  measured. So a bench commit can store the readings
  it measured in a file that had none.

The images and the cameras are the base's. An edit to the image set is not an
overlay edit.

### Measurements of the value's own

One of the two things besides points an overlay can hold is the
**measurements**, the file's `measurements/` section; the other is the
annotations (§ "Annotations of the value's own"). A value holds the base's measurements until an
edit sets its own with `with_measurements`, which returns the value with those
measurements in place and nothing else changed: the same base `Arc`, the same
deleted set and additions. A measurement names images and pixels and no point,
so replacing the measurements moves no point index, and sharing the base is
what makes a measurement edit cost the measurements alone rather than a copy of
every point, track and patch bitmap. `measurements()` reads the value's own, or
the base's where it has none, and everything that reads a value's measurements
reads them there, not off the base.

`with_measurements` checks nothing against the image set: its callers build the
measurements from rows they have checked, as the bench's measurement commit
does ([../bench/editable-measurement.md](../bench/editable-measurement.md)).

`has_edits` is whether the value differs from its base at all: a point deleted,
added or replaced, or measurements or annotations of its own. A caller that
wants the plain reconstruction reads the base directly only where it is false,
and materialises otherwise, so measurements and annotations of the value's own
are never lost to a shortcut that took the base as the value.

### Annotations of the value's own

The **annotations**, the file's `annotations/` section
([stored-annotations.md](stored-annotations.md)), are held the same way. A
value holds the base's annotations until an edit sets its own with
`with_annotations`, which returns the value with those annotations in place
and nothing else changed: the same base `Arc`, the same deleted set and
additions, the same measurements. An annotation names images and pixels and no
point, as a measurement does, so replacing the annotations moves no point
index and costs the annotations alone. `annotations()` reads the value's own,
or the base's where it has none. `with_annotations` checks nothing against the
image set: its callers build the annotations from rows they have checked, as
the bench's annotation commit does
([../bench/editable-annotation.md](../bench/editable-annotation.md)). Two
values are equal only where their annotations are.

### Two kinds of edit

A **point edit** lives in the overlay and is always delete-and-re-add. A point
that changes in any way, its position, its constraint, its normal or frame, its
track, is deleted from the base and re-added to the additions with its whole
record and whole track. Adding an observation to a track, removing one,
splitting a track, merging two, refitting a point, setting a constraint: each is
tens of rows. Deleting a point is one index in the set. There is one code path
for "a point that changed" whatever changed about it, and no partial state in
which a track and a per-observation column disagree.

A **bulk edit** is a function from a plain reconstruction to a plain
reconstruction: it materialises the current version, runs, and its output is the
next version's base with an empty overlay. Deleting an image, moving a pose,
bundle adjustment and baking a transform are bulk, because each touches an
image's worth of structure or more. The three whole-value edits above
(`apply_se3_transform`, `subset_by_image_indices`, `filter_points_by_mask`) are
bulk edits in this sense. The two compose: a run of point edits on a base, then
a bulk edit that materialises them into the next base, then more point edits on
that.

A bulk edit owes its caller the same thing a materialisation does: where the
points went. It does not return one, though, because a bulk edit is written as
a function from a reconstruction to a reconstruction and nothing else -- an
image subset, a point-mask filter or a similarity transform
-- and giving each of them a second spelling that also returns a map would be
one more thing to keep in step per edit. Instead the map is derived, once, from
the two values: `RowMap::by_scan(before, after, image_map)` walks the two point
lists side by side and reads off what happened between them. "Scanning the
answer" is described in full under [The scanned row map](#the-scanned-row-map)
below.

### Indexes are stable

A base point keeps its index while the base lives; a deleted index is a hole
that resolves to nothing and is never reused; an added point takes the next
index at or after the base's point count. So a point edit shifts no index, and
a selection, a panel, a `pt3d_<hash>_<index>` id and a GPU instance buffer all
survive an edit unchanged. Materialisation is the one operation that renumbers,
and it produces the map that says how.

A point re-added after a modification takes a new index, and the edit records
the base index it replaces against it, which is what puts it back in its place
at materialisation.

### Rust API

The type lives in
[edited.rs](../../../crates/sfmtool-core/src/reconstruction/edited.rs), and
`RowMap` in its private child
[edited/row_map.rs](../../../crates/sfmtool-core/src/reconstruction/edited/row_map.rs);
both are re-exported as
`sfmtool_core::{EditedReconstruction, PointRecord, RecordObservation, PointView,
RowMap, EditError}`. The type reaches Python as
`sfmtool.reconstruction.EditedReconstruction`.

```rust
pub struct EditedReconstruction {
    pub base: Arc<SfmrReconstruction>,
    pub deleted_points: HashSet<u32>,
    pub added: PointSet,
    /// Per added point: the base index it replaces, or `None` if it is new.
    pub replaces: Vec<Option<u32>>,
    // and, private, the measurements and the annotations of the value's
    // own, if any
}

impl EditedReconstruction {
    pub fn new(base: Arc<SfmrReconstruction>) -> Self;

    // The measurements: the value's own, or the base's.
    pub fn measurements(&self) -> &MeasurementsData;
    pub fn with_measurements(&self, measurements: MeasurementsData) -> Self;
    // The annotations: the value's own, or the base's.
    pub fn annotations(&self) -> &AnnotationsData;
    pub fn with_annotations(&self, annotations: AnnotationsData) -> Self;
    /// A point deleted, added or replaced, or measurements or annotations of
    /// its own.
    pub fn has_edits(&self) -> bool;

    // Counts, all O(1).
    pub fn point_count(&self) -> usize;
    pub fn image_count(&self) -> usize;
    pub fn base_point_count(&self) -> usize;
    pub fn index_bound(&self) -> u32;
    pub fn is_deleted(&self, index: u32) -> bool;
    pub fn live_indexes(&self) -> impl Iterator<Item = u32> + '_;

    // Column presence, answered from the base.
    pub fn feature_source(&self) -> &str;
    pub fn has_feature_indexes(&self) -> bool;
    pub fn has_keypoints(&self) -> bool;
    pub fn has_observation_confidence(&self) -> bool;
    pub fn has_observation_readings(&self) -> bool;
    pub fn observation_reading_options(&self) -> Option<ObservationReadingOptions>; // the base's, or the first record's
    pub fn has_patch_frames(&self) -> bool;
    pub fn has_patch_bitmaps(&self) -> bool;
    pub fn has_patch_surface(&self) -> bool;
    pub fn has_normal_confidence(&self) -> bool;
    pub fn has_point_constraints(&self) -> bool;
    pub fn has_reference_observations(&self) -> bool;

    // Reading one point without materialising.
    pub fn point(&self, index: u32) -> Option<PointView<'_>>;

    // The point edits.
    pub fn delete_point(&mut self, index: u32) -> Result<(), EditError>;
    pub fn delete_points(&mut self, indices: &[u32]) -> Result<(), EditError>; // all or none
    pub fn replace_point(&mut self, index: u32, record: PointRecord)
        -> Result<u32, EditError>;
    pub fn add_point(&mut self, record: PointRecord) -> Result<u32, EditError>;

    // Hashes and the commit.
    pub fn base_content_hash(&self) -> Result<&ContentHash, SfmrError>;
    pub fn point_edit_hash(&self, records: &[PointRecord]) -> Result<String, SfmrError>;
    pub fn materialize(&self) -> (SfmrReconstruction, RowMap);
}

impl RowMap {
    /// The map a whole-value edit performed, read off its input and its output.
    /// `image_map` is one entry per image of `before`, or `None` when the edit
    /// left the image set alone.
    pub fn by_scan(before: &SfmrReconstruction, after: &SfmrReconstruction,
        image_map: Option<&[Option<u32>]>) -> Result<RowMap, EditError>;
}

pub struct PointRecord {
    pub point: Point3D,
    pub observations: Vec<RecordObservation>,
    pub patch_u_halfvec: Option<[f32; 3]>,
    pub patch_v_halfvec: Option<[f32; 3]>,
    pub patch_bitmap: Option<Array3<u8>>,
    pub patch_height_codes_y_x: Option<Array2<i8>>, // optional whatever the base carries
    pub normal_confidence: Option<u8>,
    pub constraint: Option<(u8, f64, u32)>,
    pub reference_observation: Option<i32>, // an index into `observations`, or -1
    pub reading_options: Option<ObservationReadingOptions>, // what its readings were taken under
}

pub struct RecordObservation {
    pub image_index: u32,
    pub feature_index: Option<u32>,
    pub keypoint_xy: Option<[f32; 2]>,
    pub confidence: Option<u8>,
    pub reading: Option<ObservationReading>, // optional whatever the base carries
    pub patch_visibility_y_x_bits: Option<Vec<u8>>, // optional whatever the base carries
}

impl RowMap {
    pub fn forward(&self, edited: u32) -> Option<u32>;
    pub fn inverse(&self, new: u32) -> Option<u32>;
    pub fn forward_dense(&self, index_bound: u32) -> Vec<Option<u32>>;
    pub fn inverse_dense(&self, point_count: u32) -> Vec<u32>;
}
```

**Why it is shaped this way.** The base's point side and the additions are the
same `PointSet` type, which is what the split above buys: a per-point algorithm
takes a point set and an image count, so the addition set needs no schema of its
own to drift from the base's. `PointRecord` is the unit an edit trades in
because delete-and-re-add wants a whole point, not a diff, and it names no point
index: an observation's point is the record it belongs to, and the index that
identifies that point differs between the overlay and the materialisation, so
carrying one would be a second answer to a question the record already answers.
A record must carry **exactly** the base's optional columns, no more and no
fewer, which is what lets column presence be answered from the base alone and
never from a walk; `add_point` refuses otherwise, with an `EditError` naming the
column. Every edit validates before it pushes, so a refused record leaves the
addition set exactly as it was. A record's observations may come in any order:
`replace_point` and `add_point` store them sorted by image, ties in the order
given, and renumber the reference observation to follow the observation it
names, so every track in the additions, and so in the materialisation, is in
image order, as a stored track is. `delete_points` is the many-point form of
`delete_point` and holds to the same rule across its list: every index is checked
before any is deleted, so one index that names no live point refuses the whole
list and leaves the deleted set as it was. An index named twice counts once, and
an empty list changes nothing. It is atomic because the viewer pushes the list as
one version, and a version must not hold half of it.

There is no copy-on-write and no interior mutability. `&mut self` on an edit is
a write to the *overlay*, which the version owns; the base behind the `Arc` is
never written, and a caller can assert that with `Arc::ptr_eq` across any run of
point edits.

### Example

```rust
use std::sync::Arc;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

let base = Arc::new(SfmrReconstruction::load(path)?);
let mut edited = EditedReconstruction::new(Arc::clone(&base));

// Add an observation to point 42's track: read the whole record, extend it,
// and re-add. The base is untouched, and 42 stops resolving.
let mut record = edited.point(42).unwrap().to_record();
record.observations.push(sfmtool_core::RecordObservation {
    image_index: 7,
    feature_index: None,
    keypoint_xy: Some([120.5, 88.25]),
    confidence: Some(200),
});
let moved = edited.replace_point(42, record)?;

edited.delete_point(9)?;

// The plain value every algorithm consumes, plus where each index went.
let (plain, row_map) = edited.materialize();
assert_eq!(row_map.forward(moved), Some(42)); // back in its place
assert_eq!(row_map.forward(9), None);         // gone
```

## Materialisation

Materialising produces a plain `SfmrReconstruction` in which **every point keeps
its place**: a modified point goes back to the base index it replaced, carrying
its new record and track; a deleted point's slot closes up, shifting the points
after it down by one; and only a point that is new to this base is appended,
after the last base point, in the order the additions were made. The derived
indexes are rebuilt at the end. The image set is the base's, thumbnails shared
rather than copied, with the value's measurements and its annotations (its own
where it has them) in place of the base's, and the metadata's counts of them
to match.

Keeping places is what makes the materialised file readable beside the one it
came from: a point that was edited is at the same row in both, a point that was
not is at the same row unless something before it was deleted, and a diff of the
two files is the edit. It is also what makes the **row map** cheap. For base
points the map is the identity less a prefix count of the slots that emptied, so
it is stored as the sorted list of those holes and inverted by the same count;
only the additions, a handful, need an entry each. `RowMap::forward` and
`RowMap::inverse` are each a binary search, and `forward_dense` /
`inverse_dense` are there for a caller crossing a language boundary.

The tracks come out of one merge pass over the base's already-sorted runs, with
the deleted runs skipped and the modified ones swapped in at their place, then
the new runs appended: never a re-sort of eight million rows. The patch bitmaps,
which are the heaviest column, are shared with the base outright when the
materialisation neither moves a row nor changes a patch, and are the base's with
those rows replaced when only patches changed. The patch surface's rows and
statuses move with their points and observations, and are shared with the
base outright when no row moves.

## The patch surface

Where the base holds a patch surface ([patch-surface.md](patch-surface.md)),
the addition set holds one at the base's resolution, and each record is stored
with the rows and status the rule of that spec leaves. A record's height row
(`PointRecord::patch_height_codes_y_x`), its status
(`PointRecord::patch_surface_status`, a `PatchSurfaceStatus`) and each
observation's bits (`RecordObservation::patch_visibility_y_x_bits`) are
optional whatever the base carries, as its readings are: a record that states
none says nothing about them, so a caller that builds a record from what it
measured, as a bench commit of a track with no patch surface does, need not
copy the rows it never read.

- **Stated rows are the record's own.** A height row a record states is its
  statement about its own patch frame, and `replace_point` and `add_point`
  store it as stated, whether or not the frame changed; each observation's
  stated bits are stored beside it, and an observation that states no bits
  gets the default row, `1` at every included texel of the stated heights.
- **The status goes with the stated rows.** A record that states a height
  row states a measured surface, unless it states the status unmeasured, in
  which case its rows must be the default rows (every code `0` and every bit
  `1`). A record that states a height row and no status, for a patch frame
  that gives the point no patch surface, is unmeasured, as the format
  requires of such a point.
- **A status stated without rows is stored or refused.** A record that states
  the status unmeasured and no height row makes the point unmeasured, with the
  default rows (zero rows where its patch frame gives it no patch surface):
  that is how a caller forgets a patch's surface, and bits it states beside
  must be the default rows. A record that states the status measured and no
  height row is accepted where the rule below keeps, negates or resamples the
  replaced point's measured rows, and refused with `EditError::PatchSurface`,
  saying why, where the rule would leave the patch unmeasured: the replaced
  patch is unmeasured, the point is new, the record's patch frame gives it no
  patch surface, the point crossed between finite and infinite, or too little
  of the old surface, or no centre, is left in the new frame. A record that
  states neither leaves the status to the rule with the rows.
- **Omitted rows are carried by the rule.** Where a record states no height
  row, `replace_point` carries the replaced point's rows and status by the
  rule every edit follows, from the point's patch frame to the record's (its
  position, `w`, `u` and `v`): an unmeasured patch stays unmeasured, and a
  measured one is kept where the frame is unchanged or moved by less than the
  keep threshold, read again from the new frame where it moved further, and
  made unmeasured where that leaves too little
  ([patch-surface.md § The rule](patch-surface.md#the-rule)); `add_point`
  gives an unmeasured patch, since nothing says which patch's rows the record
  would continue, and refuses a record that states it measured with no height
  row. Each observation's bits are then the bits it states, else,
  with a kept or resampled patch, the bits the rule carries from the point's
  observation of the same image and feature (each matched once), else the
  default row. Bits stated on a patch that is unmeasured after the edit must
  be that default row, since nothing states what its texels are.
- **Checked.** Every row a record states is checked, with its status, against
  the format's rules for the record's patch (its shape, no bit at an excluded
  texel, an included centre texel, only `0` and excluded codes at infinity,
  the default rows for an unmeasured patch, and zero rows for a patch frame
  with no patch surface); a refusal is `EditError::PatchSurface`, naming
  which, and leaves the value as it was.
- **A record read and changed.** `PointView::to_record` states the point's
  rows and status, so a caller that changes the patch frame of a record it
  read calls `PointRecord::clear_patch_surface`, which clears the status with
  the rows, before writing it back, or it states the old rows against the new
  frame and they are stored; one that drops only the height row and the bits
  keeps stating the old status, which must then be one the rule can keep. The
  writers in the tree that change a frame build a fresh record that states
  no rows and no status (a bench commit of a track that carries no patch
  surface), build one that states rows carried into its own frame (a bench
  commit of a track that carries one,
  [../bench/editable-track.md § The patch surface](../bench/editable-track.md#the-patch-surface)),
  or clear the rows and status they read (the overlay retriangulation); the
  viewer reads
  records only to hash them. `PointRecord::agrees_with` compares the status
  where both records state it, as it compares the rows.

`PointView::patch_height_codes_y_x` and `PointView::patch_visibility_y_x_bits` read a
point's rows through the overlay, and `PointView::to_record` states them, so a
record read and written back unchanged keeps them. `PointRecord::agrees_with`
compares the rows only where both records state them.

A record does not state the point's view-direction term, which
`PointView::view_direction_term` reads: `replace_point` carries the replaced
point's from its patch frame to the record's, and a point `add_point` adds
has none
([colour-model.md § The view-direction terms](colour-model.md#the-view-direction-terms)).

Materialisation is deterministic (the same value materialises to the same value,
with the same row map) and idempotent (materialising the result, whose overlay
is empty, changes nothing and gives the identity map). It fixes the metadata
counts a save would write and stamps nothing else: the operation and the tool
are the base's, and the write timestamp is the writer's business, not a value's.
It clears `content_hash`, the field that records the hashes of the file a value
was read from, to the empty state a never-written reconstruction carries: a
materialised value holds the base's points only where the edits left them alone,
so it is not the file the base came from and must not claim to be.
`content_xxh128()` is the live answer for what it is.

The result becomes the base of the next version, with empty edits. Older
versions keep their own base and their own edits, so the history's budget counts
one copy of the light columns per materialisation rather than per edit.

## The scanned row map

A materialisation knows what it did and hands back the map for it. Every other
whole-value edit is a plain function from a reconstruction to a reconstruction,
so the map has to be recovered afterwards, from the two values.
`RowMap::by_scan(before, after, image_map)` does that. `image_map` says where
each image of `before` went, one entry per image, holding its index in `after`
or nothing for an image the edit dropped; `None` for the whole argument means
the image set did not move, which is every bulk edit but an image subset.

**The invariant it rests on is that a bulk edit never reorders the points that
survive it.** Every one of them is a selection or a per-point rewrite over the
existing list, in its existing order: the image subset filters and renumbers,
the point mask filters, a similarity transform and a bundle adjustment rewrite
every point in place, and a materialisation puts each point back in the slot it
came from. A bulk edit may **drop** points, and may **create** them (a densify,
a fresh triangulation pass, a materialisation's appended additions); the scan
reports both. What it cannot follow is a list whose survivors changed places.

**The walk.** Two heads move through the two point lists. The after point at the
write head matches the before point at the read head when its track is a
non-empty subsequence of that before point's track, once the before track is put
through the image map and the observations of dropped images are removed. On a
match both heads advance. Otherwise the scan looks ahead through the remaining
before points for the first one the after point matches: found, everything
skipped over is a deletion; not found, the after point is one the edit created,
and only the write head advances. Whatever the write head never accounts for is
a deletion too. A created row has no old index, so `inverse` answers `None` for
it, exactly as it does for a materialisation's appended additions.

**What identifies a sighting.** The image it is in, plus its feature index when
the reconstruction carries one (`sift_files`). The inline keypoint of an
`embedded_patches` reconstruction is deliberately not compared: a refinement
moves a keypoint by a fraction of a pixel without making it a different
sighting, so matching on it would report a point that an adjustment merely
improved as one the edit deleted. An `embedded_patches` point is therefore
identified by the images that see it and nothing finer, and two adjacent points
seen by the same images in the same order are indistinguishable to the scan.
That ambiguity is reachable only when one of the two is deleted and the other
kept, and the answer it gives then is one of the two rows, both of which hold a
point the same images saw. A point left with no observations at all identifies
nothing and is reported as created rather than carried over.

**Cost.** One pass over both point lists when the edit created nothing, or
appended what it created, which is what every bulk edit here does. A created
point that is *interleaved* costs a look-ahead to the end of the before list, so
a value whose new points are scattered through it in quantity degrades toward
quadratic.

**What the map holds.** A scanned map is two dense arrays, one entry per point
of each side, rather than the sorted holes a materialisation's map is. It has to
be: with rows the edit created, interleaved anywhere, a survivor's new index is
no longer its old one less the holes below it, and no amount of hole counting
recovers it. Both directions are then a lookup.

## The point map

A row map answers one question -- where did this index go? -- for one kind of
edit. `PointMap` is that question asked of *any* edit, so a caller holding a
point index across one has a single thing to read whatever the edit was: a
selection, a copied id, a constraint written against an earlier state, a panel's
prepared row.

```rust
pub enum PointMap {
    /// A point edit. Indexes are stable across it, so this is only the indexes
    /// that stopped resolving, ascending.
    Removed(Vec<u32>),
    /// A point edit that modified points: the index each held before the step
    /// and the one it took after it. Every index not named is unchanged.
    Replaced(Vec<(u32, u32)>),
    /// A point edit that created points, naming the indexes they took. Forward
    /// is the identity; the inverse has no answer for a created index.
    Created(Vec<u32>),
    /// A whole-value edit's row map: a materialisation's, or the one
    /// `RowMap::by_scan` reads off a bulk edit's input and output.
    Rows(RowMap),
    /// The steps one edit took, applied in order.
    Chain(Vec<PointMap>),
}

impl PointMap {
    /// Where the index `before` this step lands after it, or `None` when the
    /// point it named is gone.
    pub fn forward(&self, before: u32) -> Option<u32>;
    /// Where the index `after` this step came from, or `None` when this step
    /// created the point it names.
    pub fn inverse(&self, after: u32) -> Option<u32>;
}
```

It is in [edited.rs](../../../crates/sfmtool-core/src/reconstruction/edited.rs),
and reachable as `sfmtool_core::PointMap`.

**Every edit that can move an index reports one.** A bench commit hands back the
write -- a `Replaced` of its one pair for a track seated on a point, a `Created`
for one that is not -- chained with a `Removed` of the points it absorbed, and a
point deletion a `Removed`. A caller that assembles
versions therefore stores what the edit said it did rather than a translation of
it, and every such caller says the same thing the same way.

**A map is per step, not per index space.** `Removed` describes a point edit,
across which indexes are stable, so it names only what stopped resolving;
`Rows` describes a whole-value edit, which renumbers everything. Both answer
`forward` and `inverse`, and a `Chain` composes them: forward applies its steps
in order, inverse applies them in reverse, so the two-step map an image deletion
makes -- a materialisation followed by the subset's renumbering -- reads like any
single step.

**Each case is stored as what it is**, rather than as a pair of dense arrays over
the whole point set, so a map costs the size of the edit that made it: one `u32`
for a point deletion, one pair for an added observation, a sorted list of holes
plus an entry per addition for a materialisation. That is what makes it cheap
enough for a caller to keep one per edit for as long as it keeps the edits.

**`Removed` is read by binary search and so is stored ascending.** A caller
building one from a list it gathered sorts it first; every edit here already
produces one in order.

## Reading through the overlay

`EditedReconstruction::point` resolves one index without materialising: below
the base's point count it is a base index, at or above it an addition, and the
caller does not learn which. It hands back a `PointView`, a borrow into whichever
point set holds the point, with accessors for the geometry, the whole track and
every column, plus `to_record` for the owned form. The panel, the track rays,
the point picker and Go to Point read that one accessor. `patch_frame` reads the
two half-vector columns as an `OrientedPatch`: unit axes and half-sizes, the
point's position as the centre and the point's own `w`, or `None` where the
columns are absent or the row's half-vectors are zero. Putting a point on the
bench and the wire's `get_point` both read the patch through it, so the two
agree.

The counts are O(1) from `base.point_count() - deleted.len() + added.len()`, and
column presence is answered from the base, since an addition set never
introduces or removes a column. A reader that wants the whole reconstruction
takes the materialisation: that is everything in `sfmtool-core` taking
`&SfmrReconstruction`, which is most of it.

## Hashes

`SfmrReconstruction::content_xxh128` gives the content hashes a save of a value
would write, computed from the value without touching the filesystem. A `.sfmr`
section hash is defined over the **uncompressed** bytes of that section's
entries, so those bytes are the whole of what a hash needs and the archive
container and its zstd frames are the whole of what it does not. The writer
serialises each section entry through one code path with two consumers: a save,
which hashes each entry's bytes and then compresses and stores them, and
`sfmtool_sfmr_format::content_hash_of`, which hashes them and drops them. So
there is one serialisation rule and one hashing rule, and the returned
`content_xxh128` is the one a save of that value stores, including the
normalisations a write performs on its way (tracks sorted, format version and
infinity count refreshed, depth statistics and missing normals recomputed).

Nothing about the act of saving is in the hash. The write timestamp lives in the
top-level `written.json` entry, which like `content_hash.json` sits outside every
section digest
([`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md#3-write-record-writtenjsonzst)),
so two saves of one unchanged value write the same content hash and
a value hashed now still matches the file it becomes later. What a
reconstruction asserts about itself, its operation, its tool, its workspace
configuration, is inside the hash, so a caller that stamps a new operation onto
a value changes the value's hash, which is right. A base that was never written
has the hash a write of it would produce, which is what lets a point id name a
point in a value that has no file yet.

`EditedReconstruction::base_content_hash` computes that once, on first request,
and keeps it. The cost is one serialisation of the value plus one XXH128 pass
over it, with no compression; the patch bitmaps dominate both. It is affordable
on an event and not on a frame.

`EditedReconstruction::point_edit_hash` hashes a point edit that creates points.
It covers the base's `content_xxh128`, then each record's observations as the
content hash of the image that sees the point and the pixel it is seen at, then
the point that pixel set triangulates to. So two different additions on one base
hash differently, and the same addition made twice, in two sessions or after an
undo, hashes the same, which is right, since it is the same point. The image's
content hash is the base's own per-image hash (`image_file_hashes` for
`embedded_patches`, `sift_content_hashes` for `sift_files`, and the image's name
when the reconstruction carries neither); the pixel is the inline keypoint when
the base carries one and the `.sift` feature index otherwise, which is what
identifies a sighting in each mode. An edit that only modifies or deletes
creates no point and needs no hash of its own.

## Implementation notes

**The sharing rule.** A shared column is read through its pointer and never
written through it. A pass that changes the patch bitmaps takes an owned array
out (`Arc::unwrap_or_clone`, which copies only when the pointer is shared),
edits that array, and wraps a new pointer back in, once for the pass rather than
once per point. The finite/infinity conversions in
[analysis/infinity/convert.rs](../../../crates/sfmtool-core/src/analysis/infinity/convert.rs)
are where this matters: they clear or rescale a patch row per touched point, so
taking the array out around the loop is what keeps a hundred touched points from
costing a hundred array copies. A row selection (the subset and mask edits) is a
new array by construction, so it simply wraps its result. `Arc::make_mut` is
deliberately not used anywhere: it would make the columns copy-on-write, and the
value model wants a producer to be explicit about building a new array.

**The derived-index obligation.** `observation_offsets` is the prefix sum of
`observation_counts`, `image_feature_to_point` and `max_track_feature_index` are
built by walking the tracks against the feature indexes (and stay empty for an
`embedded_patches` reconstruction, which has no feature indexes), and
`infinity_point_count` counts the points with `w == 0`. Any code that edits
`tracks`, `observation_counts`, `points`, or a point's `w` in place owes a
`rebuild_derived_fields()` before the value is handed on: nothing recomputes them
lazily, and a stale `observation_offsets` indexes into the wrong run of tracks
rather than failing. The two in-place `w` mutators refresh
`infinity_point_count` themselves, because they change no track structure and so
have no other reason to rebuild.

**`ObservationSource` holds how an observation is identified, and straddles the
split.** The enum's `SiftFiles` variant holds the per-observation
`feature_indexes` and the per-image `feature_tool_hashes` and
`sift_content_hashes`; its `EmbeddedPatches` variant holds the per-image
`image_file_hashes`. A `.sfmr` file is wholly one mode, and one discriminator
selects both sets of columns at once. The pixel each observation sits at is not
part of the enum: it is `PointSet::keypoints_xy`, an ordinary per-observation
column parallel to `tracks` in either mode, selected and reordered with the
tracks like `observation_confidence`. It is `Some` for every `embedded_patches`
value, where it is the observation coordinate itself and
`validate_observation_columns` refuses a value without it, and for every value
read from a version 17 or 18 file. It is `None` only in a `sift_files` value read from
a version 16 file written without the column whose `.sift` files could not
supply it (`SfmrReconstruction::fill_keypoints_from_sift`), or one a caller
built without it; `save` reads the column from the `.sift` files for such a
value or refuses ([saving](../../gui/saving.md)).

The per-image hash vectors are addressed by image index and live in the point
set, so they do not follow the index rule above. They stay in the enum because
moving them into the image set would put a second discriminator there that has
to agree with this one, and a pair of enums that can disagree is a worse
invariant than three per-image vectors held on the point side. A pass that drops
or reindexes images therefore rewrites them in the point set
(`subset_by_image_indices`), and `PointSet::validate_observation_columns` takes
the image count as an argument to check their lengths.

**The Python side sees the sharing rule as read-only views.** Every array
getter on the `SfmrReconstruction` binding returns an array with numpy's
writeable flag cleared, so a write raises, and a caller that wants to edit
takes `.copy()`. `thumbnails_y_x_rgb` and `patch_bitmaps` are views of the
shared buffers (or `None` for a value without them). Without that flag a Python
write would land in every reconstruction sharing the buffer at once, which is
the one thing the rule forbids. [python-bindings.md](../../python-bindings.md)
§ "Reconstruction array getters" says which getters are views and which are
arrays gathered once.

**The row map's inversion has a run, not a point.** For base points the forward
map is `slot - holes_below(slot)`, and inverting it means solving
`slot - holes_below(slot) == new`. That equation has more than one solution: a
hole and the live slot after it both satisfy it, because a hole contributes
nothing to the count below itself. Writing `slot = new + m`, the difference
`holes_below(new + m) - m` falls by nought or one per step of `m`, so it is
non-increasing and a binary search finds where it crosses zero; the answer is
the **last** `m` of the crossing run, which is the only one that is not a hole.
Taking the first instead returns a deleted slot, and every read through the map
then reads a neighbour's point.

**A materialisation's addition entries need two orders.** The pairs come out in
emission order, which is base-slot order for the modified points and addition
order for the appended ones, so the list is sorted by neither index on its own.
`forward` and `inverse` each binary-search, so the map keeps the pairs twice,
once sorted by the edited index and once by the new one. They are the size of
the edit, so the second copy is free.

**A record's `NaN` is not a difference.** A free point's constraint distance is
`NaN` by definition, and `NaN != NaN`, so a structural comparison reports two
identical reconstructions as different for no reason other than that neither
constrains anything. `EditedReconstruction`'s `PartialEq` reads two `NaN`
distances as agreeing, since both say the point is at no distance from anything.

**Validation is split the same way.** `validate_observation_columns` checks that
every track row names an image of the image set (`validate_track_image_indexes`,
which it runs first: `track row {j}: image index {i} out of range for {n}
images`), that `observation_counts` has one entry per point and gives each
point exactly the track rows that name it, in point order
(`validate_track_points`), the per-observation columns against the track count
and the per-image hashes against the image count, and refuses an
`embedded_patches` value without `keypoints_xy`. A point with no observation
passes, and so does any order of the images within a point's rows.
`validate_point_columns` checks the normal confidence and the constraint triple
against the point count and its reference images against the image count, and each
reference observation against its point's track. A record's
`reference_observation` is refused unless it is `-1` or an index into its own
observations (`EditError::ReferenceObservationOutOfRange`), and like every
column it is present exactly when the base carries the column. Both are
reachable from `SfmrReconstruction`, which supplies the count the point set
cannot see, and both are what the `.sfmr` conversion and the kwargs-driven
Python editor run before handing back a value. Both run the track image check
before `rebuild_derived_fields`, because the rebuild indexes the per-image maps
by each row's image and would panic on a row past the image set. The Python
editor also runs `validate_track_points` there, since its later steps read each
point's observations; a longer `positions` first gives its new points a count of
zero. Both also check the thumbnails against the image count.

`from_sfmr_data` first checks that every column it reads by the metadata's
counts has the shape they call for (a depth histogram may be larger, since a
write computes that column again), and that every image names a camera
(`camera_indexes row {i}: camera index {c} out of range for {n} cameras`). Track
rows out of point order are sorted there, as a write sorts them
(`sfmtool_sfmr_format::ensure_tracks_sorted`), while `clone_with_changes`
refuses them. The rig and frame indexes are checked by the operation that reads
them, `subset_by_image_indices`, which returns an error for a kept image or
frame with no row and for a frame that is not there.

A record added
through `EditedReconstruction` is checked against the base's image count when it
is pushed (`EditError::ImageOutOfRange`), and the whole-value edits remap tracks
of a value that already passed, so neither runs the check again.

## Testing

`crates/sfmtool-core/src/reconstruction/data/tests.rs` covers the round trip
through `SfmrData` for both observation sources with every optional column
present, which is what pins that each column lands in the right half and comes
back unchanged; `crates/sfmtool-core/src/reconstruction/edit/tests.rs` covers the
three whole-value edits (transform, image subset, point mask) including the patch
frame and bitmap columns; and
`crates/sfmtool-core/src/analysis/infinity/convert/tests.rs` covers the passes
that edit the bitmaps in place, which is the sharing rule's only exercise inside
the crate. The Python side is exercised across `tests/rust_bindings/`, where the
binding surface is the contract: no Python-visible name, dtype or shape depends
on which half a column lives in.

The overlay is covered by
`crates/sfmtool-core/src/reconstruction/edited/tests.rs`, the row map by
`crates/sfmtool-core/src/reconstruction/edited/row_map/tests.rs`, and, from
Python, by
`tests/rust_bindings/reconstruction/test_edited_reconstruction_rust_bindings.py`.
All three build on a reconstruction carrying every optional column, so a record
that omits or invents one is a visible failure. What they pin:

- Every read through the overlay equals the same read on the materialised value
  under the row map, over pseudo-random sequences of delete, replace and add.
- A run of point edits leaves the base the same `Arc` (`Arc::ptr_eq`).
- Indexes are stable: an index that resolved before an edit and was neither
  deleted nor replaced resolves to the same record after it, and a deleted or
  replaced index resolves to nothing.
- Materialisation is deterministic and idempotent, its row map is a bijection
  from the surviving indexes onto the materialised rows, a modified point lands
  back at the base index it replaced, and a version that changed no patch shares
  the base's bitmap array by pointer.
- `delete_points` deletes each index it names once, duplicates included, and
  a list holding an index out of range or already deleted deletes nothing.
- A record is refused, with the addition set untouched, when it carries the
  wrong columns, an image the base does not hold, a bitmap of the wrong
  resolution, or no observations at all.
- A materialised value carries no file's hashes: its `content_hash` is the empty
  state.
- The hash a materialised value reports equals the `content_xxh128` a save of it
  writes, read back off the file, and two saves a moment apart write that same
  hash and two different timestamps.
- The scanned map is a bijection from the points an edit kept onto the rows that
  hold them, over an image subset (where it equals the subset's own
  renumbering), a point-mask filter (where it equals the mask) and a similarity
  transform (where it is the identity). Over a value whose points were both
  interleaved and appended it maps every survivor and reports every new row as
  created. Over a materialisation it agrees with the map `materialize` returned
  on every base point the overlay left alone, and the one place they differ is
  the one place they are answering different questions: a replaced base index
  stopped resolving in the *edited* index space the materialisation's map is
  over, while the scan follows the point's identity into the row it landed in.
- Each `PointMap` case forward and inverse, over maps built the way the edits
  build them: a removal keeping every surviving index where it was, a row map
  closing up behind what it dropped, a chain applying its steps in order and
  inverting in reverse, a replacement moving the named index and no other, and
  a creation being the identity forward with no inverse for what it made.

`crates/sfmtool-sfmr-format/src/tests.rs` pins the hashing itself: that
`content_hash_of` agrees section for section with what a write of the same data
stores, over a reconstruction carrying every optional column; that two saves
differ only in the timestamp; and that a file authored in the pre-version-8
layout (timestamp in `metadata.json`, no `written.json`) loads with the
timestamp it stored and verifies against the hashes it stored.

## Non-goals

- Row-level surgery on the base's columns. The base is never written, and
  `Arc::make_mut` appears nowhere.
- Branching, or an edit applied to a version other than the one in hand. The
  overlay is one version's worth of edits on one base.
- Persisting the overlay. A file is always a materialisation.
- The policy that decides *when* to materialise, proposed in
  [`../../drafts/sfm-explorer-editing-overlay.md`](../../drafts/sfm-explorer-editing-overlay.md).
  The point-id minting and resolution these hashes feed are
  [`../../gui/goto-point.md`](../../gui/goto-point.md).
  What the viewer does with the deleted set and the additions on the GPU, and
  the per-node history the versions live in, are in
  [`../../gui/document-model.md`](../../gui/document-model.md).
- Sharing between reconstructions beyond the two heavy columns. The track
  columns are most of the remaining bytes and are untouched by every bulk edit
  but an image deletion, so they could be shared too; they are not, until there
  is a workload measuring the difference.
- Interior mutability or observation of one reconstruction's edits by another.
  A reconstruction is a value; an operation that changes one returns a new one.
