# Expanding the views of every track

In a reconstruction that stores patches, each point carries a patch, a small
square centred on the point that stands for the piece of surface the
photographs show there, and a track, the list of images that observe the
point, each with a keypoint, the pixel where that image sees the patch's
centre. A solve builds a track from feature matches, so a track often leaves
out images that see the same piece of surface: the feature was not detected
there, or was not matched. Expanding a track's views finds those images and
adds an observation in each. `bench::expand_track_views` runs it over every
point of a reconstruction and returns a new reconstruction, with every point
at the index it had, and a report with one status per point. It adds
observations only: no observation a point has is removed or moved, and no
point, patch or camera moves.

For each point it does what the bench, the place in the viewer where a point's
track is held and judged before it is committed ([`bench.md`](bench.md)), does
when a person puts the point on it, runs *Geometry Search* and the descriptor
search, lets the evaluation that follows judge what the searches added, and
presses *Commit*, with every observation the point has kept. The two searches
are the run's two sources of views, each with a switch of its own. The
geometry search asks the reconstruction's geometry which other images see the
patch from its front, looks for the patch in each photograph around the place it
projects to, and adds each image that shows what the track's own views show as
a candidate observation at the place found. The descriptor
search asks the workspace's SIFT index, a search structure over the SIFT
descriptors of every image, for the images in which the keypoints around the
track's reference observation are found under one affine warp, and adds each
image the track does not yet name as a candidate observation where the
photograph shows the patch near the pixel the warp carries the observation to.
The evaluation scores each candidate against
the point's stored bitmap and takes in the ones that clear the track's
thresholds, whichever source proposed it. The commit's record holds the
point's observations and the ones taken in.

The per-point steps are the bench's own, specified in
[`editable-track.md`](editable-track.md): `search_geometry` (§ "Searching by
geometry"), `search_descriptors`, the evaluation (§ "Evaluating") and the
commit. `sfmtool-ops`
defines the op Expand All Track Views over this function
([`../../ops.md`](../../ops.md)), and the op is what Python's
`sfmtool.ops.run` ([Python binding](#python-binding)),
`sfm xform --expand-track-views`
([`expand-track-views-command.md`](../../cli/reconstruction/xform/expand-track-views-command.md)),
the viewer's `Expand All Track Views...` on a reconstruction row's menu and
the viewer's MCP tool `expand_all_track_views`
([`../../gui/edits/expand-all-track-views.md`](../../gui/edits/expand-all-track-views.md))
run. `sfm embed-patches` expands the views of a
patch cloud it builds, with the same view selection, before it localizes any
keypoint
([`../patch/patch-view-selection.md`](../patch/patch-view-selection.md)); this
function is the form for a reconstruction that already stores its patches.

## Rust API

The function, its options, its report and its error are in
[`bench/expand_track_views.rs`](../../../crates/sfmtool-core/src/bench/expand_track_views.rs)
and re-exported from `sfmtool_core::bench`. The op
gets the index, every image's keypoints and the photographs from the
[workspace cache](../workspace/workspace-cache.md#the-sift-index), which builds the
index where it is missing.

```rust
/// The geometry as a source of views.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct GeometryViewSourceOptions {
    /// Ask the geometry for views. `true` by default.
    pub enabled: bool,
    /// The fraction of a track's own self-agreement that an image's ZNCC to
    /// the track's reference appearance has to reach for the geometry to
    /// admit it. 0.7 by default, the default of
    /// `Thresholds::geometry_search_min_relative_zncc`.
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc: f64,
    /// The fraction it has to reach as well where the patch was found further
    /// from its projection than half the distance the search looks. 0.85 by
    /// default, the default of
    /// `Thresholds::geometry_search_min_relative_zncc_long_move`.
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc_long_move: f64,
}

/// The workspace's SIFT index as a source of views.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct SiftIndexViewSourceOptions {
    /// Ask the SIFT index for views. `true` by default.
    pub enabled: bool,
    /// How many of the image's keypoints the query is made with. 50 by
    /// default.
    #[param(show_if = "enabled", range = 1..=100000)]
    pub constellation_target: usize,
    /// The fewest of them whose matches in an image have to agree on one
    /// affine warp. The default of `SearchOptions::min_inliers`.
    #[param(show_if = "enabled", range = 3..=100000)]
    pub min_inliers: usize,
}

/// One group of settings per source of views, each with its own switch.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct ExpandTrackViewsOptions {
    pub geometry: GeometryViewSourceOptions,
    #[param(label = "SIFT index")]
    pub sift_index: SiftIndexViewSourceOptions,
}

impl ExpandTrackViewsOptions {
    /// `NoSource` where every source is off, `BadMinRelativeZncc` where the
    /// geometry's bar is not a number in `0 ..= 1`,
    /// `BadMinRelativeZnccLongMove` where its bar for a long move is not,
    /// `BadConstellationTarget`
    /// for a target of zero and `BadMinInliers` for fewer than three.
    pub fn check(&self) -> Result<(), ExpandTrackViewsError>;
}

/// Why a run has no SIFT index to read.
#[derive(Values)]
pub enum SiftIndexAbsent {
    NotBuilt,    // the workspace has no index of these images, and none was to be built
    NoFeatures,  // no image has a .sift file, so there is nothing to index
    NotWritable, // the index, or the .sift files it needs, cannot be written
}

pub fn expand_track_views(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    // The open index with every image's keypoints, or why there is none.
    sift_index: Result<SiftIndexSource<'_>, SiftIndexAbsent>,
    options: &ExpandTrackViewsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ExpandTrackViewsReport), ExpandTrackViewsError>;

#[derive(Values)]
pub struct ExpandTrackViewsReport {
    pub points: PerPoint<ExpandedTrack>, // one per point, by its index
    pub searched: usize,            // points the sources were asked about
    pub expanded: usize,            // points that gained an observation
    pub candidates: usize,          // candidate images, over every point
    pub added: usize,               // observations added, over every point
    // Of them, in images only the geometry proposed or the two placed apart.
    pub added_by_geometry: usize,
    pub added_by_sift_index: usize, // of them, in images only the index proposed
    pub added_by_both: usize,       // of them, in images both proposed at one place
    pub source_disagreements: usize, // images both proposed at places that disagree
    pub added_moved: usize,     // of the added, found half a texel or more from the projection
    pub largest_move_px: f64,   // the furthest of the geometry's added, patch-grid px
    pub refused_at_edge: usize, // images the geometry refused at the edge of its search
    // Of the added at the index's places, those half a texel or more from the
    // pixel the warp gives, and the furthest of them, patch-grid px.
    pub added_sift_index_moved: usize,
    pub largest_sift_index_move_px: f64,
    // Why the index was not asked although its source is on; `None` where it
    // was asked and where its source is off.
    pub sift_index_skipped: Option<SiftIndexAbsent>,
    pub skipped: ExpandTrackViewsSkipCounts, // points skipped, by why
}

impl ExpandTrackViewsReport {
    pub fn of_points(points: Vec<ExpandedTrack>) -> Self; // the totals read off the statuses
    pub fn point(&self, index: u32) -> Option<&ExpandedTrack>;
    // "2 moved up to 3.0 texels, 1 refused at the edge of the search"
    pub fn placement_text(&self) -> Option<String>;
    // "2 moved up to 4.1 texels", of the index's
    pub fn sift_index_placement_text(&self) -> Option<String>;
}

#[derive(Values)]
pub struct ExpandedTrack {
    pub outcome: ExpandTrackViewsOutcome,
}

#[derive(Values)]
pub enum ExpandTrackViewsOutcome {
    Searched {
        candidates: usize,      // images the sources admitted that the track did not observe
        added: usize,           // of them, the ones the evaluation took in
        added_images: Vec<u32>, // their images, ascending
        added_by_geometry: usize,    // the point's part of each of the
        added_by_sift_index: usize,  // report's four counts by source
        added_by_both: usize,
        source_disagreements: usize,
        added_moved: usize,     // the point's part of the report's three
        largest_move_px: f64,   // readings of the same names
        refused_at_edge: usize,
        added_sift_index_moved: usize,   // and of its two of the index's moves
        largest_sift_index_move_px: f64,
    },
    Skipped { why: ExpandTrackViewsSkip },
}

#[derive(Values)]
pub enum ExpandTrackViewsSkip {
    NoObservations,
    NoPatchFrame,
    SearchRefused(String),     // the search's sentence
    EvaluationRefused(String), // the evaluation's sentence
    ObservationTurnedOut,
    NoBitmap,
    CommitRefused(String),     // the commit's sentence
}

#[derive(Values)]
pub struct ExpandTrackViewsSkipCounts {
    pub no_observations: usize,
    pub no_patch_frame: usize,
    pub search_refused: usize,
    pub evaluation_refused: usize,
    pub observation_turned_out: usize,
    pub no_bitmap: usize,
    pub commit_refused: usize,
}
impl ExpandTrackViewsSkipCounts { pub fn total(&self) -> usize; }

pub enum ExpandTrackViewsError {
    NoSource,
    BadMinRelativeZncc(f64),
    BadMinRelativeZnccLongMove(f64),
    BadConstellationTarget(usize),
    BadMinInliers(usize),
    // The index handed in is not one of the value's images.
    SiftIndexImages { keypoints: usize, forest: usize, expected: usize },
    NoKeypoints,
    NoPatchFrames,
    NoPosedImage,
    ViewsMissing { got: usize, expected: usize },
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    Photograph(PhotographReadError),
    Cancelled,
}

// What the run refuses of the value without a photograph; the settings have
// `ExpandTrackViewsOptions::check`.
pub fn expand_track_views_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ExpandTrackViewsError>;
```

### Why it is shaped this way

- **The signature is the refit's.** A reconstruction in, a reconstruction and
  a report out, with the decoded photographs passed as one `ProjectedImage`
  per image and the region pool their reads reserve from, as
  [`refit_points`](refit-points.md) and [`refine_normals`](refine-normals.md)
  take them. Reading the photographs and opening the SIFT index stay the
  caller's.
- **The options are one group per source of views.** A source is a way of
  finding images that may see a track's patch. There are two: the geometry,
  which asks the cameras and the photographs, and the SIFT index, which asks
  the descriptors. Each source's group holds its switch, `enabled`, and its
  own settings beside it, so a source's group changes nothing in another's.
  Both are on by default. With every source off there is nothing to ask, and
  the run is refused (`NoSource`) and not answered with a report of points
  that gained nothing.
- **The SIFT index is an argument that can say it is absent.** A workspace may
  hold no features to make one of, and the geometry can still be asked. So the
  argument is the index or the reason there is none, and a run whose index source
  is on and whose index is absent is not refused: it asks the geometry where that
  is on, and no source where it is not, in which case every point is `Searched`
  with no candidates and the returned value is the copy of the input.
  `sift_index_skipped` carries the reason in both cases. A run with the index
  source off does not read the argument, so a caller that knows the switch is off
  passes any reason without looking for a file. An index that is present and is
  not of the value's images (another count of keypoint sets, rows matched to
  another count of images, or a row for none of them) is the caller's mistake and
  is refused (`SiftIndexImages`). The function does not check that the index is of
  the `.sift` files as they are now, which is what the caller finds one by.
- **The index's two settings are the descriptor search's.**
  `constellation_target` sets the search radius: `radius_for_feature_count`
  gives the radius around the observation that holds about that many of its
  image's keypoints, as Track View's descriptor search chooses it.
  `min_inliers` is `SearchOptions::min_inliers`. The search's other settings
  are `SearchOptions::default()`.
- **What each source added is counted, per point and in total.** A run with
  both sources says how much the second one brought: observations in images
  only the geometry proposed or the two placed apart, in images only the
  index proposed, and in images the two agreed on, with the images on whose
  place the two disagree counted as well. The per-point counts are plain fields of the `Searched`
  status beside `added`, and the report's are their sums.
- **The geometry's two settings are the bars the per-track search takes.**
  `min_relative_zncc` and `min_relative_zncc_long_move` are written into each
  point's track as `Thresholds::geometry_search_min_relative_zncc` and
  `Thresholds::geometry_search_min_relative_zncc_long_move`, the bars
  `search_geometry` reads, and have those bars' defaults. How far it looks is
  the track's `max_shift_px`, at its default. The search's other settings are
  `GeometrySearchOptions::default()`, which is what Track View's *Geometry
  Search* runs with.
- **The thresholds that judge a candidate are the bench's defaults.** A point
  that was never on the bench has no thresholds of its own, so its track gets
  the ones every track put on the bench starts with (`Thresholds::default()`),
  as the refit and the normal refinement give it. They are not options here.
- **The report carries its totals.** The per-point statuses are the record and
  the totals are sums over them, or the maximum for the two largest moves, built
  by `of_points`. They are fields, not methods, because the report is the
  values of the op, and a surface that reads the values as JSON has no method
  to call.
- **A skip reason that wraps another step's refusal is that step's
  sentence.** The search, the evaluation and the commit each have an error
  type of their own with many variants; a status says which step refused the
  point and repeats its sentence, and the count of points per step is in
  `ExpandTrackViewsSkipCounts`.

### Example

```rust
use sfmtool_core::bench::{expand_track_views, ExpandTrackViewsOptions, SiftIndexAbsent};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;

let (next, report) = expand_track_views(
    &recon,
    &views,
    &RegionPool::for_kernel_call(),
    // No index: the geometry alone is asked.
    Err(SiftIndexAbsent::NotBuilt),
    &ExpandTrackViewsOptions::default(),
    &Progress::none(),
)?;
println!(
    "{} observations added to {} of {} points, {} points skipped",
    report.added,
    report.expanded,
    report.searched,
    report.skipped.total(),
);
```

## What one point's expansion is

1. **The track.** `track_of_point` builds the point's track as the bench
   holds a point put on it: its patch frame, bitmap, keypoints and stored
   readings, every observation `in` and pinned, and the default thresholds.
   The geometry's two bars are written into the thresholds. A point with no
   observation or no patch frame is skipped here, whichever sources are on.
2. **The geometry search**, where the geometry is switched on.
   `search_geometry` runs from the point's reference
   observation, or from its first observation with a keypoint where the point
   names no reference. Every observation is `in`, so the reference appearance
   is fused from all of the track's images, each rendered at its own
   keypoint. The search projects the patch into every image, keeps the images
   that see it from its front with enough of it on the photograph, finds the
   patch in each by a keypoint search from its projection, and admits
   each whose ZNCC to the reference appearance at the place found reaches the
   bar times the track's self-agreement, the stricter bar for a long move. An
   image whose best match is on the edge of the search is refused and counted
   in `refused_at_edge`. A track that gives the search nothing to align to, as
   where fewer than two of its images hold the whole patch in frame, has each
   image scored at the projection instead, and counts none as moved or refused
   at the edge. A track whose own views do not agree with one
   another (a self-agreement under view selection's trust gate) admits none.
   An admitted image the track does not observe becomes a candidate
   observation, `out` and not pinned, with the place found as its keypoint.
3. **The descriptor search**, where the SIFT index is switched on and there
   is one. `search_descriptors` runs from the same observation, on the track
   as the geometry search left it. Its query is the keypoints of that
   observation's image within the radius `constellation_target` gives, and it
   finds each image in which at least `min_inliers` of their matches agree on
   one affine warp. An image the track does not name, neither among the
   point's observations nor among the geometry's candidates, becomes a
   candidate observation, `out` and not pinned. It stands where a search of its
   photograph around the pixel the warp carries the reference observation to
   finds the patch, or at that pixel where the search finds nothing
   ([`editable-track.md`](editable-track.md#placing-a-searched-candidate)).
   The index's rows are matched to the value's images by name
   ([gui/sift-index.md](../../gui/sift-index.md) § "Rows and images"), and a
   hit in a row that is no image of the value is left out. An observation
   with no indexed keypoint within the radius, as in an image with no `.sift`
   file or no row in the index, or with no keypoint of its own, gives no
   candidate and is not a skip. An index that
   cannot be read skips the point (`SearchRefused`).

   **An image both sources propose** gets a second candidate observation,
   at the index's place, beside the geometry's at the place its search found.
   Where the index's search found the patch from the projection, it is the
   geometry's own search with the geometry's own result, and the image keeps the
   geometry's candidate alone.
   `search_descriptors` adds nothing in an image the track
   names, so the function adds this one itself, as `add_observation` adds a
   search's hit. The evaluation judges both and takes in at most one, the
   better scored of those that clear the bars. Neither place is trusted over
   the other: the geometry's search reaches a few texels from where the
   image's pose puts the patch, and the index's a few texels from where its warp
   does, so each alone can leave out images the other adds. The image counts once
   in `candidates`. The two sources agree on it where the index's
   place is within the track's largest reprojection error
   (`Thresholds::max_projection_error_px`) of the patch centre's projection,
   and disagree where it is further. The projection stands for the geometry
   here, and not the place it found, because it is what the evaluation judges a
   reprojection error from. The distance is the one a reprojection
   error is, the length of the image's camera's
   `CameraIntrinsics::pixel_offset` from the index's place to the
   projection: the pixel distance, which on an `EQUIRECTANGULAR` camera is
   taken the shorter way round the panorama, so two places a few pixels
   apart across the seam agree. A disagreement is counted in
   `source_disagreements` whether or not the evaluation takes a candidate
   in. That bar is also the one the evaluation judges an observation's
   reprojection error by, so the index's place in an image the two disagree
   on fails it: such an image is added at the geometry's place or not at
   all. An added observation counts under `added_by_both` where the sources
   agreed on its image, whichever place was taken in; otherwise under
   `added_by_sift_index` where it is at the index's place and under
   `added_by_geometry` where it is at the geometry's. An image the point
   already observes is no candidate of either source and enters none of
   these counts.

   A point whose searches propose no new image is done: its status is
   `Searched` with no candidates, and nothing is written for it.
4. **The evaluation.** `evaluate_rendering_bitmap`, the evaluation the viewer
   runs after every step, reads every observation's view of the patch, scores
   it against the point's stored bitmap and lets the thresholds decide each
   observation that is not pinned: a candidate that clears every bar is turned
   `in`, with one `in` observation per image. Where that changes which
   observations are `in`, the track is evaluated once more so that its
   readings are taken under the observations it ends with, as the viewer
   evaluates a track again after such a change; at most four evaluations run.
   A candidate of the index is judged by the same bars as one of the
   geometry, so no observation is added on a descriptor match alone.
5. **The record.** `point_record` builds the record a commit writes from the
   observations that are `in`, in image order. The point's constraint is
   kept, as the normal refinement keeps it, since its centre has not moved.

**The point's own observations.** Each is pinned, so the evaluation does not
change its verdict, and no step here writes a keypoint, so each is written at
the keypoint it had. The one case in which an evaluation changes a pinned
observation is one it finds off its photograph, which it unpins and turns
`out`. A run removes no observation, so such a point is skipped
(`ObservationTurnedOut`) and keeps every column it had.

**The readings.** The record's readings and observation confidences are the
evaluation's, for the point's own observations as well as the added ones,
which is what a commit of the track writes. The stored bitmap is kept where
it names its reference observation. A bitmap that names none, as a point
whose reference is `-1` has, is rendered from the observation the
reference-view rule picks, and the record names that reference: this is what
every evaluation that renders the bitmap does with such a point
([`editable-track.md`](editable-track.md) § "Evaluating"). A point that
stores no reference observation and has no bitmap is written with the
reference the rule picks. The record's colour and `rms_reprojection_error`
are the ones every commit writes from its last evaluation, the colour read
at the bitmap's centre and the error over the longer track, and its normal
is written again from the patch frame.

A reconstruction with no readings column gains one where a grown point's
record brings a measured reading, by the rule of every point edit
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)):
the column stands under the options the evaluation read the record under, the
grown points' rows hold their readings, and the rows of every point that did
not grow are "not measured". [`refit_points`](refit-points.md) adds the
column the same way. Where no point grows, no column is added.

### Points at infinity

A point at infinity (`w = 0`) is searched like any other, because the
per-track *Geometry Search* searches a direction patch: view selection
projects the patch as a direction, the evaluation reads it as a bearing, and
the record is written with `w = 0` and a zero normal, as a commit writes a
bearing. The descriptor search's query reads the observation's pixel and the
index and nothing of the point, so it asks the same of a bearing as of a finite
point, and its candidates are placed as the geometry's are. Nothing in the
function divides by `w`.

### Points that are skipped

A skipped point keeps every column it had, and its status says why:

| `ExpandTrackViewsSkip` | When |
|---|---|
| `NoObservations` | the point has no observation, so there is no appearance to search with |
| `NoPatchFrame` | the point's stored half-vectors are zero, so it has no patch to project |
| `SearchRefused(sentence)` | a source's search refused the track for another reason: for the geometry, such as an observation with no keypoint; for the SIFT index, an index that cannot be read |
| `EvaluationRefused(sentence)` | the evaluation refused the grown track, such as one whose views would take more memory than `EvaluateOptions::max_cache_bytes` |
| `ObservationTurnedOut` | the evaluation turned out an observation the point already had |
| `NoBitmap` | the grown track has no bitmap to commit, in a reconstruction that stores one per point |
| `CommitRefused(sentence)` | the record was refused by `point_record` or by the point edit that writes it |

A read of a photograph that fails is not a skip: it stops the run, which
returns `ExpandTrackViewsError::Photograph` and writes nothing.

## Writing the answers

A grown track is longer than the stored one, so its record cannot be written
over the point's rows in place as the refit's is. Each record is applied as a
point edit, `EditedReconstruction::replace_point`, on an overlay over a copy
of the input, and the overlay is materialised once after the last point. A
materialisation puts a replaced point back at the index it replaced, and the
run deletes and adds no point, so every point keeps its index. A point that
gained no observation gets no edit. With no edit at all, the returned value is
the copy of the input.

The edit follows the rules of every point edit
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)):
the record's observations are stored in image order, and in a reconstruction
that holds patch surfaces the point's surface rows are carried, with an added
observation given the default visibility row. After the materialisation, a
grown point that holds a measured patch surface has its bitmap and readings
rendered and read again through the surface
(`follow_measured_surfaces`), as the refit and the normal refinement do, so
its readings are the ones every writer with the photographs gives a measured
point.

The returned value is a copy for editing, so it carries no content hash of
the file the input was read from.

## The run

**Refusals.** Read before anything is copied: the options' check (`NoSource`,
`BadMinRelativeZncc`, `BadMinRelativeZnccLongMove`, `BadConstellationTarget`,
`BadMinInliers`), then the refit's preconditions, in this function's own
error type: a reconstruction whose observations are `.sift` feature indexes
(`NoKeypoints`), one with no patch frames (`NoPatchFrames`), one with no posed
image, fewer views than images, and an observation that names an image the
reconstruction does not hold; then, where the index is asked, an index that
is not of the value's images (`SiftIndexImages`).

**Stages and progress.** `progress` reports two phases: `expand track views`,
which counts the points, and `write back`. The per-point steps run with a
progress that carries the cancel flag and reports nothing, since phases from
a parallel loop are not reported.

**Cancellation.** The flag is read before each stage, before each point and
inside the steps. A cancelled run returns `Cancelled` and writes nothing.

**Parallelism and determinism.** The points are expanded in parallel over the
rayon pool, in the bulk kernels' point order, each against the reconstruction
the run was handed. The records are applied after the loop, in index order,
so no point's search reads an observation the run added to another point,
and the answer is the same for any thread count. A point's descriptor search
runs on the worker that expands the point, not on the index's own threads, so a
worker holds one point at a time and its stack does not grow with the number of
points
([Where a batch runs](../features/lazy-kdforest-query.md#access-path)).

**Cost.** A point's geometry search searches every image that could see its
patch over the square its reach covers, so a run reads far more of the
photographs than a refit does, which renders each patch only in the images its
track observes. A point's descriptor search is one query of the index per
keypoint of its constellation. The run time on the checked-in reconstructions
is not measured.

## Python binding

Python runs the op Expand All Track Views, `expand_all_track_views`, through
[`sfmtool.ops.run`](../../ops.md#the-surfaces), which reads the photographs,
finds or builds the SIFT index of the images in the workspace, reports to a `Progress`, runs
Python's signal handlers and raises the refusals as it does for any op:

```python
from sfmtool import ops
from sfmtool.reconstruction import EditedReconstruction

done = ops.run(
    "expand_all_track_views",
    EditedReconstruction(recon),
    {"geometry": {"min_relative_zncc": 0.5}},
)
if done.changed:
    expanded, _ = done.reconstruction.materialize()
```

- **The settings** are `ExpandTrackViewsOptions` as a dict. A setting or a
  group left out is the default. Every source off is refused as
  `params.geometry.enabled`.
- **The photographs** the op reads are those of every image, since any image
  may see a patch.
- **The SIFT index** is the one the workspace has of the reconstruction's images,
  as their `.sift` files are now. Where `sift_index.enabled` is on the run extracts the
  `.sift` files and builds the index that are missing
  ([`workspace-cache.md`](../workspace/workspace-cache.md#the-sift-index)). Where there
  is still none, the run asks the geometry alone and `values["sift_index_skipped"]` says
  why: `"no_features"` where no image has a `.sift` file, as with version 1 `sfmtool`
  settings; `"not_writable"`; or `"not_built"` in a call given `images=`, which builds
  nothing. For a reconstruction that records another feature tool than `sfmtool` and has
  none of its `.sift` files the run raises a `ValueError` naming the tool.
- **`values`** is `ExpandTrackViewsReport` as `Values::to_value` writes it:
  `points`, `searched`, `expanded`, `candidates`, `added`,
  `added_by_geometry`, `added_by_sift_index`, `added_by_both`,
  `source_disagreements`, `added_moved`, `largest_move_px`, `refused_at_edge`,
  `added_sift_index_moved`, `largest_sift_index_move_px`,
  `sift_index_skipped` and `skipped`. A
  point's `outcome` is a dict with `kind` `"searched"` (and `candidates`,
  `added`, `added_images`, the four counts by source and the three readings of
  the placement) or `"skipped"`
  (and `why`, a dict whose `kind` is the reason). `points` has one dict per
  point of `done.reconstruction`, in the order of their indexes, with the
  point's `index` there.
- **`changed`** is `False` where the run added no observation and the input had no
  pending edits. A run that added none to an input with pending edits gives the input
  with them merged, and `changed` is `True`; `values["added"]` is 0 in both cases.

## Testing

[`bench/tests/expand_track_views.rs`](../../../crates/sfmtool-core/src/bench/tests/expand_track_views.rs)
runs on a synthetic textured plane seen by five pinholes, three in front of
which two observe the point, one behind the plane and a fifth in front. It
checks that the point gains an observation in each image in front that it
does not observe, within 0.3 px of the patch centre's projection, and none in
the image behind; that its own keypoints, its position, its patch frame and
its bitmap are unchanged; that with the fifth camera turned by 16 px after its
photograph was taken, further than the search looks, that image is not added,
and that a second run adds nothing; that turned by 4 px it is added within
half a pixel of where the photograph shows the patch and counted as moved,
that the option for a long move's bar reaches it, and that turned by 6.8 px it
is refused at the edge of the search and counted; that at bars of zero the
geometry admits the image turned by 16 px and the evaluation leaves it out, so
`candidates` is 2 and `added` is 1; that a point with an observation whose
keypoint is off its photograph, which the evaluation turns out, is skipped as
`ObservationTurnedOut` and keeps that observation and every column it had;
that in a reconstruction of three points (one that grows, one that already
observes the third image, one with no patch frame) each status is at its
point's index, the totals are the sums of the statuses, the skip is counted
under its reason, the points that gained nothing are unchanged, the point that
grew keeps its ranged constraint, and the values fit the values schema; that a
bearing observed by three of four far cameras gains the fourth and is written
with `w = 0`; that every source off, a bar outside `0 ..= 1`, too few views
and a reconstruction without patch frames are refused; and that the run
reports its two stages and its count of points, and stops when cancelled
before it starts and part way.

The same file tests the SIFT index as a source on an index it builds in a
temporary directory: thirty keypoints of the plane around the point, the same
thirty in every image with one descriptor each, placed at their projections.
It checks that with the index alone the point gains the images in front that
it does not observe, each counted as the index's, where the photograph shows
the patch, that with one image's keypoints planted 4 px off its observation is
still added on the patch and counted as moved, and that the image the
evaluation leaves out is a candidate and is not added;
that taking each row for the image of its number gives the same report and
reconstruction, and an index with its rows in another order, one of them of no
image of the value, adds the same images at the same places;
that with both sources the same images are added once, counted as found by
both, with no disagreement, and written as a run of the geometry alone
writes them; that an image the geometry admits at a projection the
evaluation leaves out, 16 px from where the photograph shows the patch, is
added at the index's place and counted as found by both; that with one
image's keypoints planted 50 px off, that
image is a disagreement and its observation is at the geometry's place and
counted as the geometry's, and that at 30 px off the two agree and the
image is still added; that with the fifth camera turned by 4 px and its
keypoints planted 38 px from the place the geometry finds and 42 px from the
projection, the two disagree; that with that camera turned by 38 px and its
keypoints planted 4 px past the patch, the warp's pixel is 42 px from the
projection and the place the index's search finds is 38 px from it, and the two
agree; that on a panorama whose seam is between the two
places, the projection 2 px inside the photograph's right edge and the place the
index's search finds, from a warp's pixel about 17.5 px inside its left, about
13 px inside its left, the two agree and the image is counted
as found by both; that with no index, for each reason, a run with
both sources on gives the geometry's answer and the reason, and a run with
the index alone adds nothing, returns the input's content and gives the
reason; that the counts by source of the points sum to the report's; that
the index finds the fourth view of a bearing; and that an index of another
count of images, or with a row for none of them, is refused and a run with an
index stops when cancelled.

The op's tests are in
[`sfmtool-ops/tests/expand_ops.rs`](../../../crates/sfmtool-ops/tests/expand_ops.rs)
([`../../ops.md`](../../ops.md#testing)).

[`tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py`](../../../tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py)
runs the op from Python on six points of the seoul_bull ground truth with one
observation taken out of three of the tracks. It checks that the run adds
observations, that each one the report lists is in the output and was not in the
input, and that at least one shortened track gains back its image; that the
report's totals are the sums of its statuses and the output's observation count is
the input's plus `added`; that no observation the input had is gone or moved, no
position moves and the input is unchanged; that `changed` says whether an
observation was added; that a run which adds none, on an input with a point
deleted and one replaced, gives that input merged, with one status per point at
its index there; that the geometry's bar reaches the search, with fewer
candidates at a bar of 1 and more at 0; that settings left out are the defaults;
that a setting the op does not take and every source off are refused by path, and
a value with no JSON form is a `TypeError`; that the settings are refused before
the photographs are read; that the progress receives the look for the index, the read of
the photographs, the two phases of the run, the phase `read regions` and the count
of points, and a cancelled one stops the run; and the text form and the help. For
the SIFT index it runs on six points of a copy of the 17-image fixture workspace
that has `.sift` files, with an index written at the path its key names, the key
computed in the test from the record the spec gives and the index's rows in the
reverse of the images' order. It checks that a run finds the index and asks it,
that the counts by source sum to `added` and the points' counts to the totals, and
that the index proposed an added observation, and that a run of both sources adds
no fewer observations than either alone; that the index alone adds only its own;
that a run given photographs builds nothing, and with no index there, one beside the
`.sfmr` included, and with no `.sift` file at all, gives the geometry's statuses with
the reason, and `changed` false with the geometry off; that in a workspace with no
features a run builds them and the index, each in its phase, and a second run finds both
and gives the same values, while a run whose cache was made with `build_missing=False`
writes no file and finds the index once it is there; and that an index file that is no
`.kdf` is an `OSError` for a run that reads the index and is not opened by one that does
not.

## Non-goals

- **No fit.** An added observation's keypoint is where its source found the
  patch, and the point is not triangulated again. A caller that wants the
  keypoints refined together and the points solved with them runs
  [`refit_points`](refit-points.md) afterwards.
- **No subset of points.** The run takes every point; it has no list of
  point indexes.
- **No removal.** An observation the track's thresholds would turn out is not
  removed. Removing observations is Prune Covered Observations' and the
  bench's.
