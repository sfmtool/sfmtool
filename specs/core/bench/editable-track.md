# The editable track

A track is the record of which photographs saw one point on a surface and where
in each photograph it appears. An **editable track** is a track being worked on
rather than one that exists: a list of sightings under consideration, what has
been measured about each, what the person has decided about each, and the
representation the whole thing is currently in. It is the first kind of item on
the bench ([bench.md](bench.md)), and it is a plain value with pure functions
over it, so a script that wants to grow a track under its own thresholds, or
split one by a rule of its own, does so without a window.

Two things make it more than a list of image indexes. The first is that a
sighting carries **what was measured** and **what was decided** separately: a
number is a report and never a decision, and the verdict is always the person's.
The second is that a track passes through two **stages** on the way from a set
of image patches to a reconstructed point, and which stage it is in says which
kernels apply to it and whether it can be written back at all.

Related specs: [bench.md](bench.md) (the place it sits and where its label comes
from),
[`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)
(the reconstruction value a commit writes into, and `PointRecord`),
[`../patch/cluster-patches.md`](../patch/cluster-patches.md) and
[`../patch/cluster-patch-refinement.md`](../patch/cluster-patch-refinement.md)
(the cluster stage's representation and the kernel that measures it),
[`../patch/patch-keypoint-localization.md`](../patch/patch-keypoint-localization.md),
[`../patch/zncc-self-similarity-radius.md`](../patch/zncc-self-similarity-radius.md) and
[`../patch/candidate-track-spawning.md`](../patch/candidate-track-spawning.md)
(the track stage's kernels and the pipeline an upgrade runs),
[`../patch/patch-cloud.md`](../patch/patch-cloud.md) (the frame an upgrade
builds and the shape a downgrade derives),
[`../patch/patch-view-selection.md`](../patch/patch-view-selection.md) (the
geometric and photometric gates the geometry search shares with the batch
pipeline),
[`../../formats/matches-file-format.md`](../../formats/matches-file-format.md)
(the `member_status` legend a cluster measurement carries),
[`../features/kdf-constellation-query.md`](../features/kdf-constellation-query.md)
(the query the descriptor search is one of), and
[`../../drafts/sfm-explorer-track-editing.md`](../../drafts/sfm-explorer-track-editing.md)
(the proposal for the pull-in and for showing the coherence matrix; the
searches it proposed are built and specified here),
[`../../gui/track-view.md`](../../gui/track-view.md) (the panel it is edited in), and
[`track-at-pixel.md`](track-at-pixel.md) (the operation that builds a whole
track from one pixel and hands it to the bench).

## Rust API

The value lives in
[bench/track.rs](../../../crates/sfmtool-core/src/bench/track.rs), the steps
that read no photograph in
[bench/steps.rs](../../../crates/sfmtool-core/src/bench/steps.rs), the
reading in
[bench/evaluate.rs](../../../crates/sfmtool-core/src/bench/evaluate.rs), the
fit in [bench/fit.rs](../../../crates/sfmtool-core/src/bench/fit.rs), the
normal steps in [bench/normal.rs](../../../crates/sfmtool-core/src/bench/normal.rs),
the finite-versus-bearing test the fit and the upgrade share in
[bench/classify.rs](../../../crates/sfmtool-core/src/bench/classify.rs), the
stage change in
[bench/stage.rs](../../../crates/sfmtool-core/src/bench/stage.rs), the
descriptor search in
[bench/search.rs](../../../crates/sfmtool-core/src/bench/search.rs), and the
geometry search in
[bench/geometry_search.rs](../../../crates/sfmtool-core/src/bench/geometry_search.rs), and the
commit in [bench/commit.rs](../../../crates/sfmtool-core/src/bench/commit.rs),
bound as `sfmtool.bench`.

```rust
pub struct EditableTrack {
    pub observations: Vec<Observation>,
    pub stage: Stage,
    pub origin: Option<Origin>,
    pub source: Option<TrackSource>, // provenance for a save, not an origin
    pub thresholds: Thresholds,
    pub repaint: RepaintMark,     // set by an evaluation whose repaint moved a verdict
}

impl EditableTrack {
    /// Whether the verdicts were set by the repaint of the evaluation that
    /// took the readings, and nothing has changed since.
    pub fn repainted(&self) -> bool;
    /// The track after image `image` is deleted from its reconstruction:
    /// observations in it dropped, those in later images moved down by one,
    /// with where each observation went. `None` when it observes no image at
    /// or past `image`.
    pub fn delete_image(&self, image: u32) -> Option<(EditableTrack, Vec<Option<usize>>)>;
    pub fn renumber_images(&self, new_indexes: &[u32]) -> Option<EditableTrack>;
    /// The track with its `out` observations dropped, with where each
    /// observation went. `None` when none is `out`.
    pub fn drop_out_observations(&self) -> Option<(EditableTrack, Vec<Option<usize>>)>;
}

pub struct RepaintMark { /* the verdicts and pins the repaint left */ }
// Clone gives an empty mark; equality ignores it.

pub struct Observation {
    pub image: u32,
    pub provenance: Provenance,
    pub verdict: Verdict,
    pub pinned: bool,
    pub cluster: Option<ClusterMeasurement>,
    pub track: Option<TrackMeasurement>,
}

impl Observation {
    /// Where it sits: the track keypoint, else the cluster's refined position
    /// or its seed, else nothing.
    pub fn site(&self) -> Option<[f64; 2]>;
    /// The affine shape it is read at, or `None` when only a keypoint says
    /// where it is.
    pub fn shape(&self) -> Option<[[f64; 2]; 2]>;
}

pub struct TrackMeasurement {
    pub keypoint: Option<[f32; 2]>,
    pub plain_zncc: Option<f64>,             // the tile against the stored bitmap, plain; 1 for its row
    pub plain_zncc_middle: Option<f64>,      // the same over the middle square
    pub plain_zncc_grid: Option<[[f64; 3]; 3]>, // and over each ninth of the tile
    pub seed_shift_px: Option<f64>,          // the peak against the reference render, grid px; None: not read
    pub projection_offset_px: Option<f64>,   // the sighting's distance from the point
    pub reprojection_error: Option<f64>,
    pub ray_angle_deg: Option<f64>,
    pub zncc_self_similarity_radius: Option<f64>,        // how far the tile slides over itself
    pub zncc_self_similarity_radius_middle: Option<f64>, // its middle square's
    pub zncc_self_similarity_radius_grid: Option<[[f64; 3]; 3]>, // each ninth's
    pub zncc_self_similarity_ellipse: Option<SelfSimilarityEllipseUnits>, // its region's ellipse, three units
    pub zncc_self_similarity_ellipse_middle: Option<SelfSimilarityEllipseUnits>, // its middle square's
    pub zncc_self_similarity_ellipse_grid: Option<[[SelfSimilarityEllipse; 3]; 3]>, // each ninth's, grid px
    pub zncc_self_similarity_surface: Option<Vec<f64>>, // the whole tile's ZNCC at every shift
    pub zncc_self_similarity_tolerance: Option<f64>, // the deficit it was judged by
    pub viewing_angle_deg: Option<f64>,      // the angle at the keypoint, 0 facing the patch
    pub tilt_direction_deg: Option<f64>,     // which way in the patch's plane the ray leans
    pub zoom: Option<[f64; 2]>,              // [least, most] zoom of the tile, grid px per photograph px
    pub coverage: Option<f64>,               // share of the tile on the photograph
    pub clipped_share: Option<f64>,          // share of the photograph under it at 255
    pub pair_zncc: Option<f64>,              // median ZNCC with the other `in` rows
    pub pair_zncc_grid: Option<[[f64; 3]; 3]>, // the same per ninth
    pub cell_deficit: Option<f64>,           // the worst ninth below the typical agreement
    pub reference_view: Option<ReferenceStanding>, // what the reference-view rule decided
    pub blur_matched_zncc: Option<f64>,      // the score the bars judge: the bitmap blurred to this row
    pub blur_matched_zncc_middle: Option<f64>, // the same over the middle square
    pub blur_matched_zncc_grid: Option<[[f64; 3]; 3]>, // and over each ninth
    pub bitmap_blur_sigma: Option<f64>,      // that blur's width, 0 where read plain
    pub sharper_than_bitmap: Option<bool>,   // this row sharper than the bitmap everywhere
    pub walked_px: Option<f64>,              // grid px, set when a fit refused the walk and kept the seed
    pub clamped_at_reach: bool,              // a fit took the keypoint the step through the surface held at its reach
    pub walked_to: Option<[f64; 2]>,         // where that walk would have put it
    pub walked_plain_zncc: Option<f64>,      // the tile there against the stored bitmap, plain
    pub walked_plain_zncc_middle: Option<f64>, // and its middle reading
    pub walked_plain_zncc_grid: Option<[[f64; 3]; 3]>, // and its ZNCC grid
    pub walked_blur_matched_zncc: Option<f64>, // the same tile, blur-matched, the one judged
    pub walked_blur_matched_zncc_middle: Option<f64>, // and its middle reading
    pub walked_blur_matched_zncc_grid: Option<[[f64; 3]; 3]>, // and its ZNCC grid
    pub reason: Option<Unmeasured>,          // the localizer's refusal, or why there is no score
}

pub enum Unmeasured {
    NoSeed,
    OffSensor,
    NoProjection,
    Grazing { cosine: f64 },
    SeedTooFar { offset_px: f64, bound_px: f64 },
    NoReference,                     // no reference render to align it to
    Unscorable,
    NoBitmap,                        // no bitmap on the tile's grid to score against
    BitmapPending,                   // the bitmap kept waits for the next render
}

pub enum Verdict { In, Out }

pub enum Provenance {
    Origin,
    Descriptor { feature: u32 },     // a detected keypoint, named directly
    Search { inliers: u32 },         // an image a descriptor search found
    Sweep,
    Pixel,
    Point { point: u32 },
}

pub enum Stage {
    Cluster(ClusterPayload),
    Track(TrackPayload),
}

pub struct Origin { pub version: u64, pub point: u32 }

pub struct TrackSource {
    pub content_xxh128: Option<String>,
    pub point_index: Option<u64>,
    pub world_space_unit: Option<String>,
}

// A patch file's per-observation visibility rows, for its round trip.
pub struct PatchFileRows {
    pub frame: StoredPatchFrame,
    pub rows: Vec<Option<Vec<u8>>>,  // per track observation, packed
    pub apply_on_commit: bool,       // set for a track read from a patch file
}

pub struct Thresholds {
    pub min_zncc: f64,                       // track stage: the blur-matched score against the stored bitmap
    pub min_zncc_middle: f64,                // track stage, its middle; 0 turns it off
    pub cluster_min_zncc: f64,               // cluster stage: the achieved template ZNCC
    pub cluster_min_zncc_middle: f64,        // cluster stage; 0 turns it off
    pub max_shift_px: f64,
    pub max_zncc_self_similarity_radius: f64, // patch-grid px; 3 or more turns nothing out
    pub max_projection_error_px: f64,       // source-image px; track stage only; 0 turns it off
    pub geometry_search_min_relative_zncc: f64, // judges no row: the bar a geometry search admits by
    // The bar it asks as well of a view found further than half of
    // `max_shift_px` from its projection.
    pub geometry_search_min_relative_zncc_long_move: f64,
}
impl Thresholds {
    // (min_zncc, min_zncc_middle) at the track stage,
    // (cluster_min_zncc, cluster_min_zncc_middle) at the cluster stage.
    pub fn zncc_bars(&self, stage: StageKind) -> (f64, f64);
}
// The bench's own default bars: the shift bar the localizer's search radius,
// in patch-grid px, the ZNCC bars below the cluster refinement's 0.85, the
// self-similarity bar under the largest shift the radius reads, and the
// projection error bar in source-image px.
pub const BENCH_MAX_SHIFT_PX: f64 = 6.0;
pub const BENCH_MAX_PROJECTION_ERROR_PX: f64 = 40.0;
pub const BENCH_MIN_ZNCC: f64 = 0.70;                // measured (§ "Parameters")
pub const BENCH_MIN_ZNCC_MIDDLE: f64 = 0.50;         // chosen from the same measurement
pub const BENCH_CLUSTER_MIN_ZNCC: f64 = 0.7;         // not measured
pub const BENCH_CLUSTER_MIN_ZNCC_MIDDLE: f64 = 0.7;  // not measured
pub const BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS: f64 = 2.5;
pub const BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE: f64 = 0.85;

// Putting one on the bench.
pub struct CreateTrackOptions {
    pub version: u64,                    // the origin's version serial, the caller's numbering
    pub label: Option<String>,           // None mints pt3d_<hash>_<index> or point_<index>
}

pub fn create_track(
    bench: &Bench,
    edited: &EditedReconstruction,
    point: u32,
    options: &CreateTrackOptions,
) -> Result<(Bench, CreateReport), CreateTrackError>;

// The track create_track puts on the bench, with no bench and no label. A
// caller that builds the track's record itself (refit_points) passes no origin.
pub fn track_of_point(
    edited: &EditedReconstruction,
    point: u32,
    origin: Option<Origin>,
) -> Result<EditableTrack, CreateTrackError>;

// The patch surface a track carries (`TrackPayload::patch_surface`), in
// bench/patch_surface.rs: rows stated against the frame they were read or
// measured in, carried into another frame by the reconstruction's own rule.
pub struct TrackPatchSurface {
    pub frame: StoredPatchFrame,               // the frame the rows are stated against
    pub status: PatchSurfaceStatus,
    pub resolution: usize,
    pub height_codes_y_x: Vec<i8>,             // R² codes, texel order
    pub visibility_y_x_bits: Vec<(u32, Vec<u8>)>, // per image, packed; empty when unmeasured
}

impl TrackPatchSurface {
    pub fn in_frame(&self, frame: &StoredPatchFrame) -> TrackPatchSurface;
    pub fn visibility_row(&self, image: u32) -> Vec<u8>; // its own, else the default row
    pub fn included_texels(&self) -> usize;
}

impl TrackPayload {
    // The rows in the track's frame as a commit stores it: what a commit writes.
    pub fn patch_surface_in_frame(&self) -> Option<TrackPatchSurface>;
}

pub fn create_cluster(
    bench: &Bench,
    seed: &ClusterSeed,
) -> Result<(Bench, CreateReport), CreateClusterError>;

// Steps on one track.
pub fn add_observation(
    track: &EditableTrack,
    seed: &ObservationSeed,
) -> Result<(EditableTrack, AddObservationReport), TrackEditError>;

pub fn set_verdict(
    track: &EditableTrack,
    observation: usize,
    verdict: Verdict,
) -> Result<(EditableTrack, VerdictReport), TrackEditError>;

pub fn unpin_verdicts(
    track: &EditableTrack,
    observations: &[usize],
) -> Result<(EditableTrack, UnpinReport), TrackEditError>;

pub struct UnpinReport {
    pub unpinned: usize,     // pins cleared
    pub turned_in: usize,    // by the bars, deciding the rows together
    pub turned_out: usize,
    pub bitmap_pending: bool, // the next render moves the bitmap to the rule's pick: the held
                              // reference was handed on (scores cleared, bars judge nothing),
                              // or the repaint turned the reference row out and dropped it
    pub changed: bool,       // false exactly when none of the rows was pinned
}

pub fn pin_verdicts(
    track: &EditableTrack,
    observations: &[usize],
) -> Result<(EditableTrack, PinReport), TrackEditError>;

pub struct PinReport {
    pub pinned: usize,       // pins set; no verdict moves
    pub changed: bool,       // false exactly when every row was pinned already
}

// Set as reference: the row becomes the reference and is pinned.
pub fn set_reference(
    track: &EditableTrack,
    observation: usize,
) -> Result<(EditableTrack, ReferenceReport), TrackEditError>;

pub struct ReferenceReport {
    pub observation: usize,  // the reference now
    pub was: Option<usize>,  // the reference before
    pub changed: bool,       // false when it was the reference on a pinned row
}

impl EditableTrack {
    // The reference a render renders from whatever the rule picks: the
    // payload's reference where its row is `in`, keyed and pinned.
    pub fn held_reference(&self) -> Option<usize>;
}

pub fn apply_thresholds(track: &EditableTrack) -> (EditableTrack, ThresholdReport);

pub fn verdicts_if_unpinned(track: &EditableTrack) -> Vec<Option<Verdict>>;

pub fn bar_checks(
    observation: &Observation,
    stage: StageKind,
    thresholds: &Thresholds,
) -> Option<BarChecks>;               // None: nothing at this stage measured it

pub enum BarCheck { Pass, Fail, NotJudged }

pub struct BarChecks {                // one per bar, named after it
    pub min_zncc: BarCheck,
    pub min_zncc_middle: BarCheck,
    pub max_shift_px: BarCheck,
    pub max_zncc_self_similarity_radius: BarCheck,
    pub max_projection_error_px: BarCheck,
}

impl BarChecks {
    pub fn clears_every_bar(&self) -> bool; // no bar failed it
    pub fn failed(&self) -> usize;           // how many bars failed it
}

pub fn duplicate(
    bench: &Bench,
    label: &str,
) -> Result<(Bench, DuplicateReport), DuplicateError>;

pub struct DuplicateReport {
    pub label: String,               // the copy's, after the collision suffix
    pub from: String,
    pub observation_count: usize,
}

pub fn split(
    bench: &Bench,
    edited: &EditedReconstruction,
    label: &str,
    observations: &[usize],
) -> Result<(Bench, SplitReport), SplitError>;

// Placing a sighting, and moving, sizing and turning the patch, by hand.

/// Which photograph a pixel of a gesture is in, and so which square it is
/// read against: an observation's image, the patch slid across its line of
/// sight onto its keypoint's ray, or any image by its index, the patch as it
/// stands.
pub enum Viewpoint {
    Observation(usize),
    Image(u32),
}

pub fn translate_patch_to_pixel(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    viewpoint: Viewpoint,                // the image the pixel is in, and its square
    pixel: [f64; 2],                     // where that square's centre should land
    cells: Option<&MaskedPlaneCellPositions<'_>>,  // as translate_patch's
) -> Result<(EditableTrack, TranslateToPixelReport), TrackEditError>;

/// The move itself: `by` is read on the patch's **own orthonormal axes**
/// `[u, v, n]`, in scene units. `u` and `v` slide it across its own plane and
/// `n` along its outward normal, which is the one direction a pixel cannot
/// name; a mixed `by` does both at once. `cells` are the cell positions of a
/// masked-plane fit, to place the keypoints of the observations in its
/// images from; `None` carries every keypoint.
pub fn translate_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    by: Vector3<f64>,                    // [u, v, n], scene units
    cells: Option<&MaskedPlaneCellPositions<'_>>,
) -> Result<(EditableTrack, TranslateReport), TrackEditError>;

/// What became of the cell positions a translation was given.
pub enum CellPositionsUse { NotGiven, Used, Ignored(&'static str) }

/// The observation whose carried keypoint named the place the cell
/// positions were read at.
pub struct NamingObservation {
    pub observation: usize,              // by its position in the track's list
    pub image: u32,
    pub reference: bool,                 // its image is the fit's reference's
}

pub fn sight_observation(
    track: &EditableTrack,
    edited: &EditedReconstruction,       // the photograph the pixel is clamped to
    observation: usize,
    pixel: [f64; 2],
) -> Result<(EditableTrack, SightReport), TrackEditError>;

/// One pixel brought inside `[0, width) x [0, height)`, with the pixel that was
/// asked for when it had to move. The rule the three steps above share, and the
/// one a caller holding a seed applies before `create_cluster` or
/// `add_observation`.
pub fn clamp_to_photograph(
    camera: &CameraIntrinsics,
    pixel: [f64; 2],
) -> (Option<[f64; 2]>, [f64; 2]);

/// The resize itself, to one world half-length on both axes. `moved_edge`
/// names the edge that moves, the far one held, or `None` for both about a held
/// centre -- which is the discriminator for what becomes of the sightings.
pub fn resize_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    half_length: f64,                    // world, both axes
    moved_edge: Option<Edge>,            // None holds the centre
) -> Result<(EditableTrack, ResizeReport), TrackEditError>;

/// The one size gesture that spans both stages, a pixel being meaningful at
/// either where a world half-length is not.
pub fn resize_patch_to_pixel(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    viewpoint: Viewpoint,                // whose outline is being dragged
    edge: Edge,
    pixel: [f64; 2],                     // where that edge's midpoint lands
) -> Result<(EditableTrack, ResizeReport), TrackEditError>;

/// Turn the patch about its centre, by the least rotation, toward the outward
/// normal named -- the other place a pixel cannot name -- stopping
/// `MAX_TILT_DEG` from any observation's camera.
pub fn tilt_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    normal: Vector3<f64>,                // any non-zero length; the direction is read
) -> Result<(EditableTrack, TiltReport), TrackEditError>;

/// How far from an observation's line of sight a tilt may carry the normal.
pub const MAX_TILT_DEG: f64 = 80.0;

pub fn spin_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    angle_rad: f64,                      // about the outward normal
) -> Result<(EditableTrack, SpinReport), TrackEditError>;

pub fn shape_observation(
    track: &EditableTrack,
    observation: usize,
    shape: [[f64; 2]; 2],                // cluster stage only
) -> Result<(EditableTrack, ShapeReport), TrackEditError>;

/// `radius * ||column 0||`: a shape's half-width along `u`, in that image's px.
pub fn half_width_px(shape: [[f64; 2]; 2], radius: f64) -> f64;

pub enum Axis { U, V }

pub enum Edge { PlusU, MinusU, PlusV, MinusV }
impl Edge {
    pub fn axis(self) -> Axis;
    pub fn sign(self) -> f64;            // -1.0 or +1.0
    pub fn name(self) -> &'static str;   // "+u", "-u", "+v", "-v"
    pub const ALL: [Edge; 4];
}

pub struct TranslateToPixelReport {
    pub observation: Option<usize>,      // None through Viewpoint::Image
    pub image: u32,
    pub pixel: [f64; 2],                 // where the pointer's square now sits in it
    pub center: Point3<f64>,
    pub moved: f64,                      // scene units
    pub placed: usize,                   // keypoints written
    pub changed: bool,
    pub clamped_from: Option<[f64; 2]>,  // the pixel asked for, when off the picture
    pub from_cells: usize,               // as TranslateReport's
    pub cell_positions: CellPositionsUse,
    pub naming: Option<NamingObservation>,  // as TranslateReport's
}

/// `TranslateToPixelReport` without the photograph: a caller that names a
/// displacement names no image and no pixel. `by` is reported as it was asked
/// for rather than as a length, because the **sign** of its normal part carries
/// meaning where a tangential move has nothing but its length to report.
pub struct TranslateReport {
    pub by: Vector3<f64>,                // [u, v, n], as it was asked for
    pub center: Point3<f64>,
    pub moved: f64,                      // scene units
    pub placed: usize,                   // keypoints written
    pub changed: bool,
    pub from_cells: usize,               // of them, placed from the cell positions
    pub cell_positions: CellPositionsUse,
    pub naming: Option<NamingObservation>,  // what named the place; None unless Used
}

pub struct SightReport {
    pub observation: usize,
    pub image: u32,
    pub was: Option<[f64; 2]>,
    pub pixel: [f64; 2],
    pub moved_px: Option<f64>,
    pub changed: bool,
    pub clamped_from: Option<[f64; 2]>,
}

pub struct ResizeReport {
    pub observation: Option<usize>,      // the sighting the size was named at
    pub image: Option<u32>,
    pub half: f64,                       // world at the track stage, px at the cluster stage
    pub was: f64,
    pub changed: bool,
    pub pixel: Option<[f64; 2]>,         // the edge's pixel; none for resize_patch
    pub clamped_from: Option<[f64; 2]>,
}

/// What was asked for and what happened are separate fields, the two parting
/// company whenever an observation's own view of the patch caps the turn.
pub struct TiltReport {
    pub degrees: f64,                    // how far it turned, never negative
    pub asked: Vector3<f64>,             // the unit normal named
    pub normal: Vector3<f64>,            // the one the patch now shows
    pub stopped: Option<TiltStop>,       // the observation whose cap ended it
    pub placed: usize,                   // keypoints written
    pub changed: bool,
}

/// One `Option` over the pair, "it was stopped" and "by this observation"
/// being the same fact.
pub struct TiltStop { pub observation: usize, pub image: u32 }

pub struct SpinReport { pub degrees: f64, pub changed: bool }

pub struct ShapeReport {
    pub observation: usize,
    pub image: u32,
    pub shape: [[f64; 2]; 2],
    pub half_px: f64,
    pub was_half_px: f64,
    pub changed: bool,
}

// Grow it from a SIFT index. The query reads a file and no photograph; at the
// track stage `place_search_candidates` then moves what it added onto the patch.
pub fn search_descriptors(
    track: &EditableTrack,
    observation: usize,
    keypoints: &ImageKeypoints,
    forest: &LazyKdForestU8,
    rows: &SiftIndexRows,                    // which row of the index is which image
    options: &SearchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, SearchReport), SearchError>;

pub struct SearchOptions {
    pub constellation: ConstellationParams,  // its `min_inliers` is not read
    pub radius_px: f32,                      // source-image px
    pub min_inliers: usize,
}
pub const DEFAULT_RADIUS_PX: f32;

pub struct SearchReport {
    pub observation: usize,
    pub observation_count: usize,
    pub image: u32,
    pub center: [f64; 2],
    pub constellation: usize,        // keypoints the query asked about
    pub matches: Vec<SearchMatch>,   // most inliers first
}
impl SearchReport {
    pub fn added(&self) -> usize;
    pub fn already_in_track(&self) -> usize;
    pub fn moved(&self) -> usize;          // half a texel or more from the warp's place
    pub fn largest_move_px(&self) -> f64;
    pub fn not_found(&self) -> usize;      // looked for, and left at the warp's place
}

pub struct SearchMatch {
    pub image: u32,
    pub inliers: usize,
    pub correspondences: usize,
    pub affine: [[f64; 3]; 2],       // searched image's px to this image's
    pub pixel: [f64; 2],             // where the warp puts the observation
    pub found: Found,
    pub placement: Option<SearchPlacement>,  // `None` where it was not looked for
}

/// The images whose photographs `place_search_candidates` reads.
pub fn search_placement_images(track: &EditableTrack, report: &SearchReport) -> Vec<u32>;

pub fn place_search_candidates(
    track: &EditableTrack,           // as `search_descriptors` returned it
    report: &SearchReport,
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, SearchReport), SearchError>;

pub enum SearchPlacement {
    Found {
        start: SearchStart,          // where the search that found it began
        pixel: [f64; 2],             // the candidate's keypoint
        moved_px: f64,               // from the warp's place, patch-grid px
    },
    NotFound,
}

pub enum SearchStart { Projection, Warp }

pub enum Found {
    Added { observation: usize },
    AlreadyInTrack { observation: usize },
    OwnImage,
}

pub enum SearchError {
    NoSuchObservation { observation: usize, observation_count: usize },
    NoPlace { observation: usize },
    NoConstellation { radius_px: f32, keypoint_count: usize },
    Index(String),
}

// Grow a track-stage item from its reconstruction geometry and photographs.
pub fn search_geometry(
    track: &EditableTrack,
    observation: usize,                  // the explicit reference appearance
    edited: &EditedReconstruction,       // says whether it holds patch surfaces
    views: &[ProjectedImage<'_>],         // one per reconstruction image
    pool: &RegionPool,                    // the caller's, for this call
    options: &GeometrySearchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, GeometrySearchReport), GeometrySearchError>;

pub struct GeometrySearchOptions {
    pub selection: ViewSelectParams,      // min_relative_zncc replaced by the track's own bar
}

impl GeometrySearchOptions {
    // The surface the search renders `track` through, `None` for the flat square.
    pub fn render_surface(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
    ) -> Option<RenderSurface>;
}

pub struct GeometrySearchReport {
    pub observation: usize,
    pub observation_count: usize,
    pub image: u32,
    pub reference_views: usize,
    pub self_agreement: f64,
    pub matches: Vec<GeometryMatch>,      // ascending image order
    pub refused_at_edge: usize,           // new images whose best match was at the search's edge
}

impl GeometrySearchReport {
    pub fn added(&self) -> usize;
    pub fn already_in_track(&self) -> usize;
    pub fn moved(&self) -> usize;         // added half a texel or more from the projection
    pub fn largest_move_px(&self) -> f64; // over the added, patch-grid px
}

pub struct GeometryMatch {
    pub image: u32,
    pub zncc: f64,                        // read at `pixel`
    pub pixel: [f64; 2],                  // where the search found the patch's centre
    pub projection: [f64; 2],             // where the patch's centre projects
    pub moved_px: f64,                    // the distance between the two, patch-grid px
    pub found: Found,
}

pub enum GeometrySearchError {
    NoSuchObservation { observation: usize, observation_count: usize },
    WrongStage { is: StageKind },
    NoPatchFrame,
    NoPlace { observation: usize },
    NoSuchImage { image: u32, view_count: usize },
    Photograph(PhotographReadError),
    Cancelled,
}

// The steps that read photographs, and the half of each one's validation that
// does not.
pub fn evaluate_preconditions(track: &EditableTrack) -> Result<(), EvaluateError>;

pub fn fit_preconditions(track: &EditableTrack) -> Result<(), FitError>;

pub fn set_stage_preconditions(
    track: &EditableTrack,
    stage: StageKind,
) -> Result<(), StageError>;

pub fn normal_preconditions(track: &EditableTrack) -> Result<(), NormalError>;
// The same, and that every observation names an image of `edited`.
pub fn track_normal_preconditions(
    track: &EditableTrack,
    edited: &EditedReconstruction,
) -> Result<(), NormalError>;

// Read the track as it stands, and move nothing.
pub fn evaluate(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError>;

// Move it: localize, re-triangulate, re-render the bitmap -- then read the result back.
pub fn fit(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FitOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, FitReport), FitError>;

// Render the stored bitmap (the tile of `TrackPayload::reference` where it is
// defined; otherwise the reference-view rule's pick among the `in` rows, named
// in `TrackPayload::reference`) and colour where the track-stage patch stands,
// and move nothing. A cluster, a track with no patch frame, one with fewer than
// two `in` sightings that carry a keypoint, and one whose `in` rows the rule
// finds none eligible among come back unchanged. The rows' scores still read the old bitmap, so a
// caller scores them against the new one with `score_bitmap` afterwards. An
// observation naming an image `images` holds no view for is refused
// (`EvaluateError::NoView`).
pub fn render_bitmap_in_place(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FitOptions,
    progress: &Progress<'_>,   // its cancel flag reaches the renders; nothing is reported
) -> Result<EditableTrack, EvaluateError>;

// Score every row of a track-stage track against the bitmap it holds, writing
// the scores `evaluate` writes and changing nothing else. A track with no
// patch frame or no bitmap comes back unchanged.
pub fn score_bitmap(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<EditableTrack, EvaluateError>;

// Read the colour residual of every row of a track-stage track as it stands,
// or why a row has none, into `TrackMeasurement::colour_residual`, changing
// nothing else (§ "The colour residuals"). A cluster comes back unchanged.
pub fn read_colour_residuals(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<EditableTrack, ColourResidualError>;

// `evaluate`'s reading, then, for a track-stage track with a patch frame and
// either no bitmap, a bitmap an unpin left pending its render, or an unpinned
// reference row the rule does not pick, a render from the held reference or the rule's pick (none where the
// rule picks none), `score_bitmap`, and the
// repaint, which judges the scores against the new bitmap. Where the repaint
// moves a verdict and the rule, rerun over the rows still `in`, picks another
// row, the bitmap moves to it and the rows are scored and judged again, until
// a repaint moves nothing or the pick returns to a row already rendered from
// since the last step (§ "The stored bitmap's reference"). Where the row
// rendered from is `in` with a keypoint, at least two `in` rows carry a
// keypoint, and the evaluation's tiles are on the bitmap's grid with the
// render's sampler, the bitmap is taken from the evaluation's own tile of the
// held reference or the rule's pick and the rows are scored on the
// evaluation's tiles, so nothing is rendered twice. Where fewer than two `in`
// rows carry a keypoint, both ways of rendering give no bitmap from the `in`
// rows, and the render is a bitmap for judging
// (`TrackPayload::bitmap_for_judging`, § "The stored bitmap's reference"). The
// viewer's live evaluation and every normal step end with it.
pub fn evaluate_rendering_bitmap(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    fit: &FitOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError>;

// Where the next `evaluate_rendering_bitmap` renders the bitmap from:
// `Some(Some(row))`, `Some(None)` for the render's own rule, or `None` when
// the bitmap stands. SfM Explorer names that row in its log after an unpin
// that reports `bitmap_pending`.
pub fn bitmap_target(track: &EditableTrack) -> Option<Option<usize>>;

pub fn set_stage(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    stage: StageKind,
    options: &FitOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, StageReport), StageError>;

/// The localizer with every per-view gate off, which is what both steps run.
/// The grazing pre-filter stays.
pub fn open_localizer() -> KeypointLocalizeParams;

pub struct EvaluateOptions {
    pub cluster: ClusterRefineParams,       // member gate 0: off
    pub localize: KeypointLocalizeParams,   // open_localizer, one round
    pub max_seed_offset_px: f64,            // how far a seed may sit, 64
    pub max_cache_bytes: usize,             // one round's tiles, 256 MiB
    pub reference_view: ReferenceViewOptions, // the reference-view rule's, default
}

pub struct FitOptions {
    pub localize: KeypointLocalizeParams,   // open_localizer
    pub refine: KeypointSubpixelParams,
    pub evaluate: EvaluateOptions,          // the reading a fit ends with
    pub sigma_px: Option<f64>,              // None: the base's measured reprojection noise
    pub depth_likelihood_ratio_threshold: f64, // the classification's, 25
}

impl FitOptions {
    // Every track-stage kernel (localize, refine, evaluate.localize) at
    // `resolution`, which a reconstruction storing patch bitmaps overrides.
    pub fn at_resolution(&self, resolution: u32) -> Self;
}

pub struct EvaluateReport {
    pub stage: StageKind,
    pub measured: usize,                 // track stage: rows the localizer read (a seed_shift_px)
    pub unmeasured: usize,
    pub scored: usize,                   // rows the bars can judge: track stage, those
                                         // with a score against the bitmap
    pub reference: Option<usize>,        // the cluster stage's
    pub elongated: usize,                // the cluster stage's rows not evaluated for a seed
                                         // shape elongated past MAX_PATCH_ELONGATION
    pub position: Option<Point3<f64>>,   // where the track stands; a bearing at w = 0
    pub at_infinity: bool,               // which of the two that coordinate is
    pub condition_number: Option<f64>,
    pub turned_in: usize,                // the call's net change of verdicts
    pub turned_out: usize,
}

pub struct FitReport {
    pub evaluate: EvaluateReport,        // the reading of its own result
    pub placed: usize,
    pub kept_at_seed: usize,             // rows the walk bound left at their seeds
    pub clamped_at_reach: usize,         // rows the step through the surface held at its reach
    pub position: Option<Point3<f64>>,   // the coordinate: a place, or a bearing
    pub condition_number: Option<f64>,
    pub classification: Option<TrackClassification>,
}

// One track's rays, each weighted for the test at `sigma_px`.
pub struct TrackRays {
    pub dirs: Vec<Vector3<f64>>,
    pub centers: Vec<Point3<f64>>,
    pub weights: Vec<Matrix2x3<f64>>,     // observed_ray's (1/σ)·J·R
    pub sigma_px: f64,
}
impl TrackRays {
    /// A sighting gives no ray when observed_ray declines its pixel.
    pub fn of_sightings(sightings: &[([f64; 2], usize)], images: &[ProjectedImage<'_>],
        sigma_px: f64) -> Self;
}

// The one rule every step that triangulates goes through. `held` is the
// coordinate the track has and whether it is a bearing; None for a cluster.
pub fn classify_track_rays(
    rays: &TrackRays,
    held: Option<(Point3<f64>, bool)>,
    min_depth: f64,                      // the reconstruction's min_point_depth
    threshold: f64,                      // DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD
) -> Result<Option<TrackClassification>, PointBearingInputError>;
                                         // None: too few rays for the test;
                                         // Err: centres or weights not one per ray

pub struct TrackClassification {
    pub at_infinity: bool,
    pub coordinate: Point3<f64>,         // a world point, or a unit direction
    pub reason: ClassificationReason,
    pub sigma_px: f64,                   // the noise level the rays were weighted at
    pub threshold: f64,
    pub bearing_cost: f64,
    pub depth_score: f64,
    pub midpoint_bound: f64,
    pub depth_likelihood_ratio: f64,     // the point fit's Λ; NaN where none ran
    pub distance: f64,                   // from the observing cameras' centroid; NaN for a bearing
    pub min_depth: f64,
    pub num_views: usize,
    pub max_pair_angle_deg: f64,
}

impl TrackClassification {
    /// The call and the numbers behind it, as one sentence. A number that is
    /// `NaN` for this outcome (a bearing's distance, the Λ of a fit that did
    /// not run) is left out rather than printed.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;   // Display
}

pub enum ClassificationReason {
    ScoreCleared,               // finite: the depth score reached the threshold
    MidpointBoundCleared,       // finite: the midpoint bound did, where the score did not
    BearingCostBelowThreshold,  // a bearing: no depth can clear it
    ScoreBelowThreshold,        // a bearing: neither the score nor the bound reached it
    // The consumer rule, where the verdict and what can be stored disagree.
    HeldPointKept,              // finite verdict, no usable fit: the usable held place stays
    NoUsablePoint,              // finite verdict, written as the bearing
    BearingBehindCamera,        // bearing verdict, written as the point fit's point
    LeftUnusable,               // neither describes the sightings: the held coordinate stays
}
impl ClassificationReason {
    pub fn name(self) -> &'static str;   // "score_cleared", …, as the bindings carry it
}

impl EditedReconstruction {
    // Measured once per base, through `progress`, and shared by every version
    // cloned from it; a cancelled measurement (the outer Err) keeps nothing.
    pub fn base_reprojection_noise_px(
        &self,
        progress: &Progress<'_>,
    ) -> Result<Result<f64, String>, Cancelled>;
    pub fn base_min_point_depth(&self) -> f64;
}

pub struct StageReport {
    pub from: StageKind,
    pub to: StageKind,
    pub changed: bool,
    pub fit: Option<FitReport>,            // the upgrade's
    pub reference: Option<usize>,          // the downgrade's
}

impl StageReport {
    /// What the change did beyond moving the stage, as the clause that follows
    /// the stage phrase, its own separator included: a caller that writes that
    /// phrase in its own words adds this rather than printing the whole report
    /// behind its own sentence and stating the stage twice.
    pub fn detail(&self) -> String;
}

// The one step that writes the reconstruction.
pub fn commit(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<(EditedReconstruction, CommitReport), CommitError>;

pub struct CommitReport {
    pub point: u32,
    pub changed: bool,
    pub replaced: Option<u32>,
    pub map: PointMap,
    pub observation_count: usize,
}

impl CommitReport {
    /// The points the commit deleted because `in` observations had been pulled
    /// from them, ascending. Read off `map`.
    pub fn absorbed(&self) -> &[u32];
    pub fn label(&self, node: &str) -> String;
}

// The view-direction term the committed point would have, with no commit made.
pub fn committed_view_direction_term(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Option<[f32; 3]>;
```

### Why it is shaped this way

**A value in, a value out, for every step.** There is no `&mut` anywhere, so a
refused step leaves nothing half-applied and a caller holding both the before
and the after can go back. The creating steps take the bench because they mint a
label and put the new item on the list, which is the bench's business, and each
returns the label it minted; the steps on
one track take the track alone, and the caller installs the result with
`Bench::replace`. That split is what stops a verdict from touching the list.

**The measurement slots are per stage and optional.** A track put on the bench
from a point has a keypoint and no cluster seed; one started from a pixel has a
seed and no keypoint; an observation added to a track-stage track has both, the
keypoint where it sits and a seed carrying the shape it was added with. Two
slots, each `Option`, say which of those a given sighting is, and they say it per
observation rather than per track, so a report computed against the track as it
stood when a task began still applies when it finishes. Where both are present
the keypoint is where the sighting is: every reader that asks where an
observation sits takes the keypoint first (`Observation::site`).

**The verdict and the pin are separate fields.** `verdict` is what the person
has decided and `pinned` is whether they decided it by hand. Without the second,
a threshold box would either be unable to propose anything or would silently
overwrite a judgement, and the whole difference between the bench and the batch
pipeline is that here the numbers are shown and the person decides.

**Reading and moving are two steps, not one.** `evaluate` is a measurement of
the track as it stands: it fills the measurement slots and leaves the position,
the frame, the bitmap and every keypoint exactly as they were. The one thing it
sets beyond the readings is each unpinned verdict, to what the bars say about
those readings (§ "Evaluating").
`fit` is the modification, and it **ends by calling `evaluate` on its own
result**, so the numbers a fit leaves behind are a reading's numbers and the two
steps can never give two accounts of one track. A person asking "is this track
right?" and a person saying "make it right" are asking different questions, and
a single step that measured by refitting could only ever answer the second. It
is also what lets a caller run `evaluate` on its own after every change to a
track, which the viewer does ([`../../gui/bench.md`](../../gui/bench.md) §
"Live evaluation"): a reading that moves nothing needs nobody to ask for it.

**Each photometric step publishes its photograph-free refusals.** A caller that
runs `evaluate`, `fit` or `set_stage` somewhere expensive -- on a worker, after
decoding a dozen images -- wants the refusals that were knowable from the track
alone *before* that work, not behind it. So the conditions that need no pixels
are their own functions: whether the track stage has a patch to read against
(`evaluate_preconditions`), that plus enough `in` observations for a fit to
align one to the reference of another (`fit_preconditions`), and whether an upgrade has two
sightings to triangulate from or a downgrade has the frame and the position it
projects (`set_stage_preconditions`). The two-`in` rule is a fit's and not a
reading's: a lone sighting is its own reference and a fit would have nothing to
align to it, while reading one sighting reports a sighting with nothing to
align to it, which is an answer. Setting the stage a track is
already at is not among them -- that is the change that does nothing, reported
as `StageReport::changed = false`. Each step calls its own before anything else,
so the answer a caller gets in advance and the answer the step would have given
cannot drift, and the conditions that *do* need the views stay inside the step
where the views are.

**The commit reports an index map.** `map` is the `PointMap` the write made --
the pair `replaced -> point`, or the created index, chained with a `Removed` of
the points it absorbed when there are any
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)
§ "The point map"). A caller carrying a selection, a point id or an undo across
the commit reads that one field, in the same vocabulary every other edit answers
in. `point` and `replaced` stand beside it for the caller that wants the write
itself rather than the mapping -- re-seating a track with `with_origin` takes
`point` -- and `absorbed()` reads the removal step back off the map, which is
what the label's sentence counts.

**The origin's version serial is opaque.** It is a `u64` the caller numbers its
own versions with. Core neither mints nor interprets it; what core does with the
origin is decide whether a commit replaces a point or creates one.

**The track source is provenance, not an origin.** `source` is where a track
was read from when it was read from a point or a patch file: the source
reconstruction's content hash, the point's index and the world-space unit,
which a save writes into the file's `source` ([patch-file.md](patch-file.md)).
It does not say whether a commit replaces or creates, and it needs no caller
version.
A track put on the bench from a point carries that point's source; a track
loaded from a patch file carries the file's source and no origin, so its
commit appends. A caller that can identify the version a patch file came from
may set an origin with `with_origin`, or load with `origin_version`; the
source stays what the file said.

**The decoded views are a named input.** `evaluate`, `fit` and `set_stage` take one
[`ProjectedImage`](../../../crates/sfmtool-core/src/patch/normal_refine/params.rs)
per image of the reconstruction -- a camera, a pose and a tiled photograph
([`TiledPhotograph`](../camera/view-region-pyramids.md)) -- indexed by
image index, exactly as every other photometric kernel takes them. A
reconstruction carries poses and lenses rather than photographs, so decoding and
caching stay the caller's, and the same call serves a viewer with a warm cache
and a script that just read the files.

**Each step reads through the region pool its caller made.** The steps that
read photographs -- `evaluate`, `evaluate_rendering_bitmap`, `fit`,
`set_stage`, `render_bitmap_in_place`, `score_bitmap`, the normal steps,
`search_geometry`, and the runs and searches
built on them (`refine_normals`, `refit_points`, `build_track_at_pixel`,
`far_field_sweep`, `find_nearby_tracks`) -- take a `&RegionPool` beside the
views: the caller makes one with `RegionPool::for_kernel_call()` for the call,
and a step that runs another passes its pool down
([view-region-pyramids.md](../camera/view-region-pyramids.md) § "Rust API").
Their own reads go through the render entry points with one `ViewRegions` per
view of the patch in hand: the cluster stage's member grids (the template and
the self-similarity tiles, `sample_source_member_grid`), the masked-plane
crops (`render_source_tile`), and
the grown plane's value and Sobel reads (`read_source_samples`). So do the
patch kernels below them, with the pool passed down: the cluster refinement
([cluster-patch-refinement.md](../patch/cluster-patch-refinement.md)), the
view selection ([patch-view-selection.md](../patch/patch-view-selection.md)),
and the reference view, the stored bitmap and the keypoint kernels
([reference-view.md](../patch/reference-view.md),
[patch-keypoint-localization.md](../patch/patch-keypoint-localization.md),
[keypoint-subpixel-refinement.md](../patch/keypoint-subpixel-refinement.md)).
A track-stage reading reads each row's tile and the reference view's pair
readings through one `ViewRegions` per row, so member coherence's renders of
the `in` rows reuse what their tiles read. A read that fails is the step's
`Photograph(PhotographReadError)` error (a cancelled read is its `Cancelled`),
never a refused row: where an inner step turns failures into values -- the
grown plane's renders, the track-at-pixel cascade's members, the far-field
sweep's refits, `refine_normals`' and `refit_points`' points -- the first read
that failed is kept and returned in place of the result.

**The settings derive `Params`.** `GrownPlaneNormalOptions` and
`MaskedPlaneNormalOptions`, and the bench's `FitOptions` with every settings
type inside it, have a schema, JSON conversion and range checks
([params.md](../../params.md)).

**The kernel parameters are not the track's thresholds.** `EvaluateOptions` and
`FitOptions` carry what the kernels are allowed to do; the track's `Thresholds`
are what the *painting* judges the result against. Keeping them apart is what
makes a box a question about verdicts rather than about numbers: moving one
repaints, and it cannot change what was measured. The one bar a fit reads is
`max_shift_px`, and it reads it as a bound on where the fit may put a sighting,
never as a gate on what the kernels see (§ "The fit's walk is bounded by the
person's bar").

**Neither step lets a kernel drop a sighting.** Both default their localizer to
`open_localizer`: the four per-view gates
(`max_shift_px`, `min_absolute_zncc`, `min_relative_zncc`,
`max_member_zncc_self_similarity_radius`) off. A gate deletes a view from the
kernel's answer, and a deleted view is a row the bench would show empty for a
reason nothing recorded; on the bench the deleting is the person's, through a
verdict or a threshold they can see and move. The grazing pre-filter stays, and
the reading states it per row (`Unmeasured::Grazing`). `max_shift_px` goes to a large finite bar
rather than to infinity, because the kernel reports "this keypoint left the
photograph" as an infinite shift and that signal still has to land.

### Example

```rust
use sfmtool_core::bench::{
    apply_thresholds, commit, create_track, set_verdict, unpin_verdicts, Bench,
    CreateTrackOptions, Verdict,
};

let bench = Bench::new();
let (bench, report) = create_track(&bench, &edited, 1207, &CreateTrackOptions::default())?;
let track = bench.track(&report.label).expect("just put on");

let every: Vec<usize> = (0..track.observations.len()).collect();
let (track, _) = unpin_verdicts(track, &every)?;         // the point's rows, to the bars
let (track, _) = set_verdict(&track, 3, Verdict::Out)?;  // this photograph is not it
let (track, painted) = apply_thresholds(&track);          // the rest, from the numbers
println!("{} in, {} out", painted.turned_in, painted.turned_out);

let (next, commit_report) = commit(&edited, &track)?;
println!("{}", commit_report.label("bull"));
```

## Observations, provenance and verdicts

An observation names one image of the reconstruction and one place in it.
Observations are **appended and never renumbered** by a step on the track, so an
index into the list is stable for the life of the track: an agent holding an
index after a verdict still holds the same observation, and a measurement is
keyed by the index of the observation it was taken of. The one thing that
renumbers them is deleting an image from the reconstruction, which is not a step
on the track but a change to the image set its observations index into
([When an image is deleted](#when-an-image-is-deleted)).

**Provenance** is where the sighting came from, and it is shown rather than
used, with exactly one exception: a commit deletes the points that `Point`
observations were pulled from. No kernel reads it.

`Descriptor` and `Search` are two kinds because they name two things.
`Descriptor` names **one detected feature**, which the observation sits exactly
on: it is what a cluster started on a `.sift` keypoint carries. A search's
observation sits wherever that image's affine warp puts the pixel that was
searched from, which is in general no feature at all; what stands behind it is
the number of correspondences that agreed on the warp, so that is the number
`Search` carries, and it is what ranks the images a search finds against one
another.

**A verdict** is `in` or `out`. `in` observations are what the kernels run
over and what a commit writes. `out` is every other observation: one added and
not yet measured, one the thresholds did not take, or one the person refused.
It stays in the list so a later search does not propose it again and so the
refusal stays visible. **A pin** says the verdict was set by hand, and the
thresholds leave a pinned verdict where it is. **Unpinned means the bars
decide**: every evaluation and every threshold painting sets an unpinned verdict
to what the bars propose, so an unpinned `out` is one nobody has ruled on.

**One `in` observation per image.** A track cannot observe an image twice. A
second observation in an image already held is allowed, and is shown and scored
like any other, but turning it `in` while the other is `in` is refused naming
the observation that holds the image. This is the same rule the cluster kernel
spells `duplicate_image`.

## The two stages

**The cluster stage** is a `.matches` cluster with its cluster-patches section,
in memory: a **reference** observation, a **radius**, a template cut around the
reference, and per observation a seed (a position and a 2x2 affine shape in that
image's pixels), the refined absolute position and shape, the achieved ZNCC and
its middle reading and ZNCC grid (`zncc_middle` and `zncc_grid`, § "The middle ZNCC" and § "The ZNCC grid"), the shift from the seed, the observation's own tile's ZNCC self-similarity radius with its middle and grid, and a status in
the `member_status` legend. No pose, no position, no normal. It is what a track
is when it starts from a pixel or from a search hit. The template is `Option`
because cutting it reads the reference's pixels: a track carries one once an
evaluation has run, and none before that.

**The track stage** is an `embedded_patches` point that is not in the
reconstruction yet: a position, a flag saying whether that position is a place or
a bearing, an
[`OrientedPatch`](../../../crates/sfmtool-core/src/patch/cloud.rs) frame, a
patch bitmap with the observation it is the render of
(`TrackPayload::reference`, where it names one) and a colour, and per
observation a keypoint with its
score against the bitmap and that score's middle reading, the distance to its
correlation peak against the reference render, its reprojection error, its ray angle and its tile self-similarity
radius. It is what a track is when put on the bench from a committed
point.

**`TrackPayload::at_infinity` is where that one bit lives, and not the frame's
`w`.** The same three numbers are a world place at `w = 1` and a unit bearing at
`w = 0`, and the frame carries a `w` of its own for the kernels that project its
corners -- but a track can carry the bit with no frame at all. A point put on the
bench from a reconstruction with no `patch_u_halfvec` column has no patch to
read a `w` off, and a bearing it came from is still a bearing: a reader that went
to the frame would call it a place one unit from the world origin, publish it
under `position`, and commit it back at `w = 1`. So `create_track` takes the
point's own `w`, `fit` takes the classification's, and everything that states
which of the two it is holding -- Track View's Edited-mode header word, the wire's choice
of `direction` over `position`, the commit's `w`, the reading's report -- reads
the flag. Where a frame exists the two agree, and every step that writes one
writes both.

### The cluster stage's units

The affine shape a cluster observation carries, seeded or refined, is the same
`S` the `.matches` cluster-patches section stores: the map from the detector's
canonical **keypoint frame** onto that image's pixels. It is a scale and not a
size. What makes it a size is the cluster's **radius**: the patch is the square
`[-radius, radius]` of keypoint-frame units, so a sighting's pixel half-width
along a column is `radius * ||column||`, and a shape read without the radius
says nothing about how large the patch is.

The radius lives on the cluster payload, and it is the one place the size is
written down:

- **An evaluation runs the refinement kernel at it**, in place of the radius in
  the kernel parameters it is otherwise handed. A round run at another radius
  would register a different square from the one the person put on the bench, so
  a seed's meaning cannot change under it.
- **A seed named in pixels is divided by it.** `ClusterSeed::from_pixel` takes a
  half-width in source-image pixels, exactly as creating a point from a pixel
  does, and stores `radius_px / radius` per unit, so the patch spans the pixels
  that were asked for. A `.sift` feature's own shape is already in these units
  and is stored as it is.
- **Both stage transitions convert through it.** The `.sfmr` rule for a
  keypoint's shape states a patch's half-axes in pixels, so a downgrade divides
  the projected columns by the radius and an upgrade multiplies the reference's
  by it before framing the patch. A track taken down and put back up is the
  size it was.
- **Everything that draws reads it**: the bench layer's parallelogram in the
  Image Detail panel and Track View's tile. A cluster carries its
  radius from the moment it is started, so a seed is drawn at the size it was
  named before anything has read a photograph, and an evaluation that finds the
  same scale leaves the outline where it is.

The template carries no radius of its own. Two copies of one number could
disagree, and a template that disagreed with the seeds it was cut from would be
a cut of a square nothing else was measured over.

### Finite points and bearings

A track-stage track stands on one of two things, and its frame's `w` says
which: a **place** at `w = 1`, whose coordinate is a world point, or a
**bearing** at `w = 0`, whose coordinate is a unit direction and whose frame is
tangent to the direction sphere. That is the `.sfmr` rule for a point row
([`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md)
§ "Points at infinity"), and the payload's `position` holds whichever the frame
says, so the coordinate and the frame's centre are one thing in both.

**Every step that triangulates decides which, on one test.** The test is not
the bench's: `classify_track_rays`
([`classify.rs`](../../../crates/sfmtool-core/src/bench/classify.rs)) runs the
point-or-bearing likelihood-ratio test of
[`../reconstruction/batch-triangulation-api.md`](../reconstruction/batch-triangulation-api.md)
§ "Point or bearing", the one reclassifying a whole reconstruction
(`classify_points_at_infinity`) and discovering points at infinity
(`find_points_at_infinity`) decide on, and places a finite track by the same
consumer rule reclassification places a point by. The question it asks of a
track's sightings is the one a person asks of the photographs: does giving the
track a depth explain where it was seen better than a direction alone does, by
more than the noise could explain?

- **The rays.** Each `in` sighting's pixel becomes a world ray and a 2×3 noise
  weight through `observed_ray`, at the camera model and pose of its image
  (`TrackRays::of_sightings`). A pixel the camera model cannot take back to
  itself (past a fisheye's wide-angle blend) gives no ray, as it gives none in
  the reconstruction-level test; when fewer than two `in` sightings give one
  the fit is refused (`FitError::TooFewRays`). The same rays feed the linear
  solve whose condition number the payload keeps.
- **The noise level** the weights are over is the reconstruction's measured
  reprojection noise (batch-triangulation-api.md § "The measured noise
  level"), unless `FitOptions::sigma_px` gives one. It is the **base's**,
  measured on the first request and kept on the `EditedReconstruction` for
  every version cloned from it (`base_reprojection_noise_px`): a version
  differs from its base by a handful of edited points against a measure over
  every observation of every finite point, and a run of edits shares the base,
  so a fit does not re-read a `sift_files` base's `.sift` files. The
  measurement comes first in a fit or an upgrade that takes it, in a `measure
  noise` phase in the first tenth of the step's `Progress` range (with `read
  pixels`, counting the `images` whose `.sift` file is read, and `residuals`,
  counting `observations`, inside it), and the step's own work reports in the
  rest; a step that finds the level given or kept takes no share for it. A
  step cancelled during the measurement is `FitError::Cancelled` and keeps no
  level, so the next step measures again. A base with no
  observation of a finite point has no level, and a fit there without
  `sigma_px` is refused (`FitError::NoNoiseLevel`) rather than run at a guessed
  one. In the viewer that is the Fit button's refusal; an agent passes
  `sigma_px` to `fit_bench_track` or `set_bench_track_stage`. The measure is
  never finer than the **keypoint resolution**, the finest pixel coordinate an
  `f32` keypoint states (batch-triangulation-api.md § "The measured noise
  level"), so keypoints at the exact projections of their points, whose
  residuals are 0, still weight their rays, and the bench, reclassification and
  discovery read one level on such data.
- **The verdict** is `is_finite` on `bearing_score` at
  `FitOptions::depth_likelihood_ratio_threshold` (25 by default): finite where
  the bearing's cost reaches the threshold and either the depth score or the
  midpoint bound does (`score_cleared`, `midpoint_bound_cleared`), and a
  bearing otherwise (`bearing_cost_below_threshold` when the bearing's own cost
  is under it, since no depth can lower a cost by more than the cost itself;
  `score_below_threshold` when neither the score nor the bound reached it).
- **A finite verdict is placed** by `fit_usable_point`, the plain least-squares
  point fit, started from the track's position when it holds a place (a bearing
  is no place to start from, and a cluster holds nothing). The point is kept
  where it is *usable*: in front of every observing camera, no nearer any of
  their centres than the reconstruction's minimum point depth
  (`min_point_depth`, `DEFAULT_MIN_DEPTH_FRACTION` of the median distance from
  a finite point to an observing camera, cached beside the noise level), with a
  fitted `Λ` that itself reaches the threshold. Otherwise a held place that is
  usable itself is kept, as reclassification keeps a usable stored point
  (`held_point_kept`), and with none the track is written as its bearing
  (`no_usable_point`).
- **A bearing verdict writes the score's bearing**, the eigenvector the test
  fitted, when it is in front of every observing camera. One behind a camera
  describes no sighting there, so the track is placed by the point fit instead,
  with no bar on its `Λ` since the verdict asked for none
  (`bearing_behind_camera`), and when that gives no usable point either the
  track keeps the coordinate it held, or takes the bearing when it held none
  (`left_unusable`): a sighting that looks the other way is the person's to
  turn out.

Where reclassification leaves a point it agrees with exactly as stored, a fit
re-places it: the fit has just moved the sightings, so the held position is a
start, and an answer only when the fit from it finds no usable point. Otherwise the two decide alike, and on the stored
sightings of the seoul bull ground truth and two Kerry Park solves they agree
on every point (§ "Testing").

`TrackClassification` carries the verdict, the reason, and the numbers behind
it: `sigma_px`, `threshold`, `bearing_cost`, `depth_score`, `midpoint_bound`,
the point fit's `depth_likelihood_ratio` (`NaN` where no fit ran), the
`distance` of a placed point from the observing cameras' centroid (`NaN` for a
bearing), `min_depth`, `num_views` and `max_pair_angle_deg`. Its sentence
names the reason in the test's own terms and ends with the noise level, the
ray count and the widest pair angle, and a number that is `NaN` for the
outcome is left out rather than printed:

```text
finite at (1.2034, -0.5521, 6.8810): depth score 132.0 over the 25 threshold,
likelihood ratio 131.9, 515.212 from the observing cameras, at 0.216 px noise
over 10 rays up to 1.204 deg apart
```

**The test settles the cases an inverse-depth z-score gets wrong.** On an
ill-conditioned solve the z-score can clear 4 on a depth nothing in the
photographs supports, since the least-squares midpoint of near-parallel,
slightly inconsistent rays lands wherever the inconsistency throws it, and a
depth the photographs do place can fall under 4 when the noise it assumes is
larger than the capture's. The test fits both models to the same sightings at
the measured noise, so the first gets a score under the threshold and the
second a large one; `z` is a diagnostic the reports print and nothing decides
on.

**A patch is square.** Its two half-extents are equal: the patch begins as a
square in a photograph, and turning it only tilts it. A square in a photograph
unprojected axis by axis does not always stay square, because a lens that is not
locally uniform -- a fisheye far off its axis packs more angle into a radial pixel
than into a tangential one -- stretches the two half-axes differently, and that
stretch belongs to the projection, not to the surface. So wherever a frame is
built from a shape the half-extents are set to their geometric mean
(`OrientedPatch::squared`), which keeps the patch's area, and a fit squares the
frame it is handed before anything registers against it, so a track whose
stored frame is not square comes out of its next fit square.

**A fit registers against the frame the track has.** A `w = 0` patch is
tangent to the direction sphere and a fit of one registers against *that*: no
promotion to a provisional depth, because a frame promoted to a depth the rays
do not carry re-warps every view, and the alignment then walks sightings onto
whatever detail the re-warped reference render happens to match. What comes out of
the fit is the classification's, applied to the frame the fit ran against:

| Was | Is | The frame |
|-----|----|-----------|
| bearing | bearing | the refined direction, the tangent frame re-pinned on it, at the angular half-extents it had |
| bearing | place | the axes are kept, and the half-extents become the world ones that keep the patch the size it looked as a bearing in the images of the `in` observations |
| place | bearing | the frame is re-expressed as the tangent one, and the half-extents become the angular ones that keep the patch the size it looked as a point in the images of the `in` observations |
| place | place | the centre moves, the axes are kept, and the half-extents are scaled to keep the patch the size it looked in the images of the `in` observations, which a fit that moves the point in depth would otherwise change |

All four keep the patch the size it looked in the photographs the track is
seen in, so the next round registers the square the person has been looking at.

**The size is matched in the observing images, one scale for both axes.** The
patch's size in one image is the geometric mean of its two projected
half-axes, each half the pixel distance between the projections of two opposite
edge midpoints, measured through that image's own camera model and pose -- so a
fisheye's compression toward its rim is part of the number, and a bearing's
edge midpoints project as directions. With `t_i` the old frame's size in the
image of the `i`-th `in` observation and `c_i` the new frame's at a trial
extent, a small patch's projected size is linear in its half-extent, so scaling
the trial by `k` makes it `k c_i`, and the `k` that minimises
`sum_i (ln(k c_i) - ln t_i)^2` is

```text
k = exp( mean_i ln(t_i / c_i) )
```

the geometric mean of the per-view ratios. The fit is in logarithms because the
error is a ratio -- a patch twice too large in one image and half the size in
another is equally wrong in both -- and so that an image seeing the patch far
larger than the others, from a camera much closer to it, does not outweigh them
by the size of its numbers. The trial extent is the old one multiplied (to a
place) or divided (to a bearing) by the geometric mean distance from the `in`
observations' cameras to the point, which is the exact answer for a camera
looking straight at the patch; the fit then corrects for the obliquity and the
lens across a factor near one, where the linearity holds best. Both directions
are the same criterion, so a place taken to a bearing and back is the size it
started at, up to that linearity and to the tangent frame's axes being the ones
it is re-expressed on.

Where no `in` image measures both frames -- nothing projects, or a size is not a
positive finite number -- the trial extent stands, and where the observing
distance is not defined either, the numbers are carried over unchanged.

The reference is the `in` observations' images and not the camera cloud,
although `materialize_points_at_infinity` gives a whole reconstruction's bearings
their world size at the distance from the camera-cloud centroid. That rule has
no particular photograph to answer to; the bench's does, because what the person
judges is the patch in the photographs that see it. The two differ by the ratio
of the two distances, which on a capture that walks away from the point is large:
a point two metres from the three cameras that see it and eleven from the
centroid comes out more than five times too large in every one of them, which
on a fisheye runs it off the image circle and the localization then fails.

**The cluster-to-track upgrade goes through the same test**, over the
refined cluster positions: a capture that only ever stated a direction becomes a
`w = 0` track rather than a point at a depth its rays never carried. There the
reference observation's shape is unprojected at unit distance, where a
fronto-parallel half-axis *is* the tangent of the angle it subtends, which is
what an infinity patch's half-extent is. Either way the two unprojected
half-axes are squared to their geometric mean.

**A commit writes `w` as the track has it**, and nothing there re-decides: that
was settled by the fit that wrote the frame. A bearing's row carries the unit
direction as its coordinate and a zero normal with a zero normal confidence,
which is what the format states for `w = 0`; the point map and
[`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)'s
`replace_point` / `add_point` take either, and the materialised value counts the
row in `infinity_point_count`.

**The hand edits keep a bearing a bearing.** A slide and an edge drag move the
centre, which for `w = 0` is a direction, so the moved centre is renormalised
and the half-extents are divided by the same factor -- scaling a bearing and its
tangent frame together leaves every corner the same direction, which is what
keeps the far edge where it was. A turn is about the frame's own normal, which
for a bearing is minus the direction, so it keeps the tangency. Every one of
them carries the payload's coordinate with the centre.

**A reading reports a bearing as one.** `EvaluateReport` carries `at_infinity`
beside its coordinate for the reason the payload does, and the per-observation
*ray angle* at `w = 0` is the angle between the sighting's ray and the direction
itself. Both the projection and that angle go through the homogeneous transform,
which folds out the pose's translation at `w = 0`: applying it to a unit
direction would measure against a phantom point one unit from the world origin,
which is the one thing a bearing is not.

### The fit's walk is bounded by the person's bar

The kernels a fit runs stay gate-free and cap-free, for the reason
`open_localizer` gives: a sighting that does not belong is turned out by the
person or by a threshold, not deleted from the evidence by a kernel. What *is*
bounded is where a fit may put a sighting. A row whose refined keypoint lands
further than `max_shift_px` from its seed, measured on the patch's plane in
grid px, keeps the seed, records how far the peak sat in `walked_px`, and still
casts its ray -- from the seed. The
`FitReport` counts them in `kept_at_seed`.

A track whose patch surface is measured and not flat is localized by the step
through its surface alone, whose reach is one grid px
([../patch/patch-keypoint-localization.md § Through a measured patch surface](../patch/patch-keypoint-localization.md#through-a-measured-patch-surface)).
A row that step moved to its reach keeps the keypoint the step held there,
which the refine pass does not move further, is read there like any other,
and carries `clamped_at_reach`; the `FitReport` counts them in
`clamped_at_reach`. Track View's status cell reads "moved to the reach of the
step through its surface" for such a row.

The bound is not a verdict and turns nothing out: a correlation that jumped onto
a similar detail elsewhere in the photograph would otherwise hand the
re-triangulation a place the person never pointed at, and on a near-parallel
track that is the difference between a bearing and a scrambled point at some
invented depth. The reading that follows scores the row where it sits, like any
other. Only a fit sets and clears the flag; an evaluation leaves it alone,
because the statement is about what a fit did rather than about what the
photographs show.

**The refusal can be overruled, so the fit keeps what it refused.** Beside
`walked_px` the row carries `walked_to`, the refined keypoint the bound turned
away, and `walked_blur_matched_zncc`, the blur-matched score against the
stored bitmap of the tile rendered at `walked_to`, the score the bars judge,
with `walked_blur_matched_zncc_middle` and `walked_blur_matched_zncc_grid`
beside it, and the same three read plain (`walked_plain_zncc`, `_middle`,
`_grid`). Every reading that scores the
rows against the bitmap scores the tile at `walked_to` too, the evaluation a fit
ends with among them, so the two scores are always against the same bitmap
(absent where the track has no bitmap or the tile could not be read). Set
beside the row's own `blur_matched_zncc`, read at the seed, the
two say whether the walk found the same detail better or a different detail. A person
who judges the walked place right **accepts the walk** by putting the sighting
there with `sight_observation(track, edited, i, walked_to)`: that is a hand
placement like any other, so the sighting is pinned and its measurement,
the three walk fields among it, is dropped. There is no separate step for it,
because what it writes is exactly what that step writes.

The bar is the track's own `max_shift_px`, the same bar the painting judges a
seed shift by and the radius the evaluation looks for each peak within. Its
bench default, 6 grid px, is the keypoint localizer's own search radius.

### The middle ZNCC

Every ZNCC a stage measures between two patch bitmaps comes with a second
reading of the same samples (the cluster stage's `zncc_middle`, the track
stage's `plain_zncc_middle` and `blur_matched_zncc_middle`), taken over only the middle of the
patch: the centred square half the grid's width, the rows and columns `R/4 ..
R - R/4` (the middle `12 x 12` of a `24 x 24` grid). Each channel is
mean-removed and normalized over that square alone, with the same window
weights, so the number is the ZNCC the two bitmaps would have given had the
patch been only its middle.

It exists because a whole-patch ZNCC can be high for reasons that have nothing
to do with the pixel at the patch's centre. A small near object, such as a
birdhouse on a pole, has a patch that is mostly the distant houses behind it. A
pixel at a depth edge has half its patch on the far surface. A facade whose
railings repeat along the epipolar line agrees with a copy of itself one
repeat away. In each case the whole patch matches and the middle does not.
Reading the pair shows whether an agreement is carried by the pixel's own
neighbourhood or by its surroundings.

No second render is made. At the cluster stage the refinement reads the
member's samples once more at the map its winning evaluation used and
correlates them with the reference's own samples (`ClusterRefineResult::
member_zncc_middle`). At the track stage the row's score is its tile against
the stored bitmap (§ "The reference view", "The scores against the stored
bitmap"), and the middle is that tile and that bitmap read with the whole
tile's weights outside the middle square at zero (`BitmapScore::plain_zncc_middle`).
Where the bitmap is blurred for the row, `blur_matched_zncc_middle` reads the
middle against the same blurred bitmap as the whole tile's
`blur_matched_zncc`; where it is not, it is the plain middle reading. The
bitmap's own row reads `1` in both, not computed. The tile at a refused walk's
pixel is read the same way, into `walked_plain_zncc_middle` and
`walked_blur_matched_zncc_middle`.

At the track stage the whole-patch `blur_matched_zncc` has the bar
`min_zncc`, and the middle reading has a bar of its own, `min_zncc_middle`,
which `0` turns off; the cluster stage has its own pair, `cluster_min_zncc`
and `cluster_min_zncc_middle` (`Thresholds::zncc_bars`). The track stage's
middle bar defaults to `BENCH_MIN_ZNCC_MIDDLE`, `0.50`: in the measurement
behind the track stage's bars a middle bar beside the whole bar changes the
objective by little either way, and at `0.50` it turns out a few more of the
wrong views most similar to the true content (§ "Parameters"). Where it is on
it sits no higher than the whole-patch bar: the middle covers a quarter of the
samples, so on a correct sighting it scatters more and reads markedly lower
than the whole, and a higher middle bar would turn out correct sightings the
whole bar keeps. The middle bar reads `blur_matched_zncc_middle`. A middle reading is `None`
wherever its stage's whole-patch reading is and
where the middle cannot be read (fewer than eight samples with data in both, or
every channel flat). A row with no middle reading clears the middle bar, the
way a row with no self-similarity reading clears
`max_zncc_self_similarity_radius`.

### The ZNCC grid

Beside the whole-patch and middle readings, every ZNCC a stage measures comes
with nine more readings of the same samples (the cluster stage's `zncc_grid`,
the track stage's `plain_zncc_grid` and `blur_matched_zncc_grid`): one per cell of a
three-by-three split of the whole square of the patch, the rows and columns
cut at `R/3` and `R - R/3` (`8 x 8` cells of a `24 x 24` grid). Each cell is
mean-removed and normalized alone, as the middle is, with every pixel weighted
equally. The window plays no part: its fall-off would leave a corner cell with
almost no weight, and its disk would cut a corner cell to half its pixels, so
the grid reads the corners of the square the whole-patch ZNCC leaves out, and
every cell is a full `8 x 8`. The grid is `grid[row][col]` from the top-left
cell, in the layout the patch tile is drawn in, so a cell sits over the part of
the tile it read.

At the track stage the bitmap is the reference observation's `R×R` render, so
it covers the whole square. At the cluster stage the reference is one view,
sampled over the whole square beside its support.

The middle reading says whether an agreement is carried by the pixel's own
neighbourhood. The grid says where in the patch an agreement or a disagreement
is: a depth edge through one side of the patch, an occluder in one corner, a
moving object across the bottom row. It is computed where the middle reading is
and from the same samples, with no second render: `ClusterRefineResult::
member_zncc_grid` at the cluster stage; at the track stage the row's tile
against the stored bitmap over each cell, every sample with data in both
weighted equally (`BitmapScore::plain_zncc_grid`, and
`BitmapScore::blur_matched_zncc_grid` against the same blurred bitmap as the
whole tile where the bitmap is blurred for the row, the plain grid where it is
not; every cell `1` on the bitmap's own row); and `walked_plain_zncc_grid` and
`walked_blur_matched_zncc_grid`, the tile at the refused walk's pixel against
the same bitmap. No bar judges it. It is `None` wherever its stage's
whole-patch reading is, and a
single cell is `NaN` where it cannot be read: the reference or the bitmap flat
over it, or too few of its samples with data in both.

### The ZNCC self-similarity radius

At both stages, every observation with a pixel carries its own tile's **ZNCC
self-similarity radius** (see
[`zncc-self-similarity-radius.md`](../patch/zncc-self-similarity-radius.md)):
how far, in patch-grid pixels, the tile's `R×R` grid can slide over itself and
still match itself as well as a true match between two views would: the
semi-major axis of the ellipse fitted to the shifts where its ZNCC against
itself, interpolated between whole-pixel shifts, is at or above that level,
`0 ..= 3` with `3` read as "3 or more", under the default
`SelfSimilarityParams`. The tile is exactly the `R×R` grid of the observation in
the frame the stage reads it through: at the track stage the frame anchored at
the observation's keypoint, rendered at resolution `R` as a stored patch bitmap
is, and at the cluster stage the member grid sampled at its seed geometry by
cluster refinement's own `sample_member_grid`, the grid its member gate reads.
It is read [the overlap way](../patch/zncc-self-similarity-radius.md#the-overlap-reading),
every sample as data: at each shift only the samples both windows hold are
correlated, so no pixel from outside the tile enters a reading, and a reading is
the same number the member gates and the culls on a stored bitmap compute.

`zncc_self_similarity_radius` is the whole tile's radius,
`zncc_self_similarity_radius_middle` its middle square's, and
`zncc_self_similarity_radius_grid` each cell's of the ZNCC grid's split.
`zncc_self_similarity_ellipse` and `zncc_self_similarity_ellipse_middle` are the
whole tile's and the middle's ellipses, each its two semi-axes, whether each may
be longer, the major axis's angle and its 2×2 matrix, in grid px, in
source-image px, and along the patch's `u` and `v` in the scene's world-space
unit, or degrees for a patch at infinity, through the keypoint-anchored
patch frame the tile is rendered through (§ "The ellipse in other units" of
[`../patch/zncc-self-similarity-radius.md`](../patch/zncc-self-similarity-radius.md));
at the cluster stage, through the seed shape, with none along the patch.
`zncc_self_similarity_ellipse_grid` is each cell's ellipse in grid px, whose
major axis is the direction the cell can slide in.
`zncc_self_similarity_surface` is the whole tile's ZNCC against itself at every
shift of the `(2r + 1)²` square, row-major from `(dx, dy) = (-r, -r)`, `1` at the
centre and `NaN` where the tile is flat.
`zncc_self_similarity_tolerance` is the deficit `ε + mean_c (n / s_c)²` the tile
was judged by, so the region the ellipse is fitted to is the surface at or above
`1 -` that value; it is `None` where the tile is flat. All are `None` where the
tile could not be rendered or sampled.

`max_zncc_self_similarity_radius` judges the whole tile's radius, and no bar
judges the middle, the grid, the ellipse's minor axis or angle, the surface or
the tolerance. A tile
that slides over itself further than the bar and still matches, such as a
straight edge or a flat patch, is one whose position a match cannot pin, and
the painting turns it out. The radius reads at most `r`, `3` by default, which
stands for "that far or further", so a bar of `3` or more turns nothing out. The
default, `BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS` (2.5 patch-grid px), sits
under that, so a tile that still matches itself at the edge of the search, such
as a straight edge or a flat area, is turned out; a corner or a busy texture
reads under `1`. It is the same bar as the keypoint localizer's member gate
(`DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS`; [its default and
why](../patch/patch-keypoint-localization.md#the-member-gates-default)), and a
compile-time check keeps the two equal. A row with no reading clears the
bar, as a row with no middle reading clears `min_zncc_middle`, and a `NaN`
reading fails it.

The bench judges the self-similarity radius in its painting and never through a
kernel's gate. The evaluation's cluster refinement therefore runs
with its own member gates off (`EvaluateOptions::default()` sets
`cluster.max_member_zncc_self_similarity_radius` to `0`, which also turns off
the whole-grid gate at the refined shape that shares the bar, and
`cluster.max_capped_cells` to `CELL_COUNT`), as the track stage's
`open_localizer` does, so no member of a bench cluster is
`RejectedUnlocalizable`, `RejectedUnlocalizableRefined` or
`RejectedUnlocalizableCells`. The up-front gate reads the same radius from the
same tile, so a member the batch pass would refuse is a row the painting turns
out at the same bar.

### The reference view

A track-stage evaluation also reads what each observation's tile could
contribute to the point's patch bitmap, and runs the **reference-view rule**,
which picks the one `in` observation whose tile could stand as the bitmap
([../patch/reference-view.md](../patch/reference-view.md)). The tile is the one
the self-similarity reading takes, rendered once for both. For every row with a
pixel the evaluation writes:

- `viewing_angle_deg`: the angle between the patch's normal and the direction
  from the patch, anchored at the keypoint, to the camera; `0` facing the patch;
- `tilt_direction_deg`: the direction in the patch's plane, from `u` towards
  `v`, of the ray from the camera, along which the view foreshortens the patch
  and an error in the normal shears the tile; `None` within `0.1°` of facing;
- `coverage`: the share of the tile's samples on the photograph; through a
  measured surface, the share of its samples at included texels that are on
  the photograph and seen by the row's image;
- `clipped_share`: the share of the photograph's own pixels inside the tile's
  outline that are `255` in any colour channel.

Across the `in` rows that have a tile it then writes:

- `pair_zncc`: the median of the row's ZNCCs with the other `in` rows, from
  member coherence's matrix, rendered at the evaluation's resolution and
  sampler, anchored at each row's keypoint;
- `pair_zncc_grid`: per ninth of the tile, the median over the other rows of
  the two tiles' ZNCC in that ninth, read from the tiles the evaluation
  rendered;
- `cell_deficit`: the most the row's `pair_zncc_grid` falls below the track's
  **typical agreement**, the median of the rows' `pair_zncc_grid` in that
  ninth over the rows whose tile has every sample of it on the photograph,
  over the ninths whose typical agreement is at least `0.5` and where the
  row's own tile holds texture (its ninth's self-similarity ellipse under the
  cap along its minor axis) and has every sample on the photograph;
- `reference_view`: a `ReferenceStanding`, the rule's decision about the row:
  `cost`, its `ReferenceCost` (the cost in grid px and the radius, the step
  on a radius at the cap, the angle factor and the four penalties it is the
  product of) or the `ReferenceExclusion` that
  left it out (`NoTile`, `Coverage` or `BackFacing`); `reference`, whether it
  is the pick; `pick_cost`, the pick's cost, with `cost_ratio()` the row's
  cost over it; and `costliest_term`, the `ReferenceTerm` that adds most to
  the row's cost over the pick's (`None` for the pick and a row left out).

The readings are `read_track`'s
([../patch/reference-view.md](../patch/reference-view.md)), the same the stored
bitmap is picked by, and plain: no tile is blurred. An `out` row is not
considered: its agreement readings are `None`. A contested `in` row, whose
image another observation holds, is never `in` beside it, so the rule reads
one row per image. The rule picks exactly one row wherever some row is
eligible: it renders a tile with at least 90% of it on the photograph. No bar judges these readings, and the painting
proposes the same verdicts with or without them.

**The scores against the stored bitmap.** Where the track carries a bitmap on
the tiles' grid, every row with a tile, `in` or `out`, is then scored against
it ([../patch/blur-matched-zncc.md](../patch/blur-matched-zncc.md) § "Scores
against the stored bitmap"). This is the row's **score**, the reading the bars
judge and the painting ranks rows by:

- `plain_zncc`: the row's tile's windowed ZNCC with the bitmap as stored, over
  the samples with data in both, weighted by member coherence's window, or
  each weighted equally where the track carries a measured surface and the
  tile and bitmap are its renders through it (`RenderSurface::of_track`;
  the window follows the render, `PatchWindow::for_render`,
  [patch-view-selection.md](../patch/patch-view-selection.md#the-shared-render-and-score-helpers));
- `plain_zncc_middle` and `plain_zncc_grid`: the same tile and bitmap over the
  middle square and over each ninth (§ "The middle ZNCC", "The ZNCC grid");
- `blur_matched_zncc`: `plain_zncc` after the bitmap, and only the bitmap, is
  blurred to the row's sharpness, where the bitmap is sharper than the row's
  tile along every direction by the ratio of 1.25; `plain_zncc` where it is
  not, not computed again;
- `blur_matched_zncc_middle` and `blur_matched_zncc_grid`: the middle square
  and each ninth read against the same blurred bitmap as `blur_matched_zncc`;
  the plain readings where the bitmap is not blurred;
- `bitmap_blur_sigma`: that blur's width in grid px, `0` where the pair was
  read plain;
- `sharper_than_bitmap`: whether the row's tile is sharper than the bitmap
  along every direction, a candidate to replace the reference.

The row the bitmap is the tile of (`TrackPayload::reference`) reads `1` for
the whole, the middle and every cell, plain and blur-matched, and `0` for the blur,
with no `sharper_than_bitmap`, and is not computed. **The bars judge the
blur-matched score**, whole, middle and grid alike. The plain score charges a
row for detail the bitmap carries and the row's tile cannot, so a view that is
out of focus reads lower than its content deserves; blur matching blurs only
the bitmap, only where it is sharper than the tile along every direction, and
only until it reaches the tile's sharpest direction, so what is left of the
disagreement is the content, not the focus. A blurred view of the right place
is a view to keep, and the ZNCC bars are not there to catch focus: of the
blurred true members in the measurement (§ "Parameters") that clear the
geometry bars, the default bars turn out 2.1%, where the plain score's `0.65`
turned out 5.2%. The self-similarity bar is another matter: it turns out 55%
of the blurred members. The plain readings stay beside the blur-matched ones
to show what blur matching changed. A row the track has no
bitmap to read against, before its first render or after a step dropped the
bitmap, has no score: its `reason` is `NoBitmap` where the localizer read it,
and the bars leave its verdict where it is (`bar_checks` is `None` for it).
So does a row of a track whose bitmap an unpin kept only until the next
render replaces it (`TrackPayload::bitmap_pending`, below): no row is scored
against that bitmap, not even by an `evaluate` that renders nothing, and its
`reason` is `BitmapPending`. A
row the localizer could not read (`SeedTooFar`, `Grazing`, `NoReference`,
`Unscorable`) has no `seed_shift_px`, but where it has a score against the
bitmap the bars judge it all the same: `bar_checks` judges a track-stage row
whenever it has that score, the shift bar does not judge a row with no shift,
and `EvaluateReport::scored` counts the rows it judges. A row whose ray grazes
the patch plane is proposed `out` whatever its readings (§ "Evaluating"). A
step that moves verdicts afterwards leaves the scores, since they are read
against the bitmap, which a verdict does not change, except where it turns the
bitmap's own row `out`, or unpins the held reference's row where the rule
picks another row (§ "The stored bitmap's reference").

**Which reading each reader takes.** The localizer places the row: it aligns
each view to the render of the track's reference observation, which is the
stored bitmap, `seed_shift_px` is the distance to its peak, and its own gates
are off on the bench. So the alignment and the score read one comparison, and
every reader of a row's ZNCC reads the score against the bitmap:

| Reader | Reads |
|---|---|
| The bars (`bar_checks`, `apply_thresholds`, `verdicts_if_unpinned`), the cells' colours and the painting's ranking | the blur-matched score against the bitmap, `blur_matched_zncc` and `blur_matched_zncc_middle` |
| Track View's *ZNCC* column, grid and sort | the blur-matched score; the cell's hover shows the plain and blur-matched scores side by side |
| The wire's `plain_zncc*` and `blur_matched_zncc*` | both; its description says the blur-matched ones judge |
| Track at Pixel's own gates (the median ZNCC its members and finish judge) | `blur_matched_zncc` and `blur_matched_zncc_middle`, over the `in` rows other than the reference row ([track-at-pixel.md](track-at-pixel.md)) |
| The commit's `observation_confidence`, and `create_track` reading it back | `blur_matched_zncc`, the reference row's `1` among them; read back into `blur_matched_zncc` alone |
| The commit's stored readings (`plain_bitmap_zncc`, `blur_matched_bitmap_zncc`), and `create_track` reading them back | both, as `float32`, the reference row's `1` among them; read back into `plain_zncc` and `blur_matched_zncc`, in preference to `observation_confidence` |
| The fit's walk and *Accept walk*'s hover (`walked_blur_matched_zncc`, `walked_blur_matched_zncc_middle`, `walked_blur_matched_zncc_grid`) | the blur-matched score against the bitmap of the tile at `walked_to`; `walked_plain_zncc*` beside them judge nothing |
| Nearby tracks, the geometry search, cluster-stage rows | their own kernels' ZNCCs |

The standing always agrees with the verdicts. The rule decides over the rows
that are `in` when the track is read, so a step that then moves a verdict --
the evaluation's own repaint, `apply_thresholds`, `unpin_verdicts` or
`set_verdict` -- brings the standings into line without reading anything: a row
turned `out` loses its agreement readings, and the rule runs again over the
rows that are still `in` and that it decided on, from the readings they carry
and on the inputs it read last time. Those readings were taken under the old
`in` set and a row turned `in` has none, so it has no standing until the next
evaluation reads it; the viewer
reads a track again after every step and after a repaint (§ "An evaluation
that only follows a repaint does not repaint again"), so what it shows settles
on the next reading. An `out` row is therefore never named the reference view,
and `stage_data.reference_view_observation` never points at one. The other
readings are kept on the row as they are, and are as stale as they are after a
step until the next evaluation.

### The stored bitmap's reference

`TrackPayload::reference` names the track's **reference observation**: the
row `TrackPayload::bitmap` is, or is to be, rendered from. With a bitmap, the
bitmap is that row's render. `None` means the track has no reference
observation, and a bitmap beside it is not the render of one of its rows: a
bitmap for judging, or, for a point read from a file, a fused mean an older
file stores or the render of an observation an edit has since removed from
the point. Where the reference-view rule picks no row, no render gives a
bitmap ([../patch/reference-view.md](../patch/reference-view.md) § "The
stored bitmap"). Without a bitmap it is the
reference the track carries until the next render. `create_track` reads the
point's stored reference with or without a bitmap, so a point from a file
whose bitmaps were dropped comes onto the bench with its reference, and a
point with a display bitmap comes on with the reference that bitmap was
rendered from (a pick only the display render made, for a point the file
stores at `-1`).

**A bitmap that names no row follows the rule's pick.** A track whose
reference is `None` beside a bitmap that is not one for judging (a point
stored at `-1` with a fused mean an older file stores, or a file older than
`.sfmr` v12, which the loader reads as `-1`) has its
bitmap rendered from the reference-view rule's pick at the first evaluation
that renders where the rule picks a row
(`bitmap_target`, `evaluate_rendering_bitmap`), and the reference becomes that
pick. Pins play no part, since no row holds such a bitmap. This is the rule
every writer follows: a render runs the reference-view rule for a point at
`-1`. Where the rule picks none, no render would replace the bitmap, so it
and the `None` reference stand, and a later evaluation whose
reading picks a row moves the bitmap. A plain `evaluate`, which renders nothing,
scores the rows against that bitmap. A commit after the render saves the pick as
the point's reference observation.

The reference follows its row through every step that reorders or removes
other rows. A step that makes the bitmap stale while the reference row stays
on the track and `in` drops the bitmap and keeps the reference
(`drop_stale_bitmap`):

- a step that moves the patch (§ "Placing, sizing and turning by hand");
- `sight_observation` on the reference row, which moves its keypoint.

A step that takes the reference row off the track or out of the `in` rows
drops the bitmap and the reference together (`drop_bitmap`):

- `delete_image` or `split` taking the reference row off the track;
- a verdict step that turns the reference row `out`: `set_verdict`, and
  `apply_thresholds` (which the evaluation's repaint and `unpin_verdicts`
  run), both of which bring the reference view into line with the verdicts
  (`restate_reference_view`).

A bitmap with reference `None` is not one row's render, so the steps of the
second list keep it.

**The pin of the reference row holds the reference.** On the bench only the
reference-view rule or the person changes the reference, and the pin of the
row the reference is on says which of the two decides:

- **A pinned reference row keeps the reference.** Every render of a new
  bitmap on the bench -- the viewer's live evaluation
  (`evaluate_rendering_bitmap`, which renders the bitmap again with
  `render_bitmap_in_place` and scores every row against it with
  `score_bitmap`), a fit, and the normal steps -- renders from the track's
  reference where its row is `in`, carries a keypoint and is pinned
  (`EditableTrack::held_reference`), whichever row the rule would pick. The
  bitmap is then that row's tile at its current keypoint, through the current
  patch, and the reference stays. A track put on the bench from a point has
  every row pinned, so the point's stored reference stays until the person
  unpins its row; a reference kept by a stale-making step is rendered from
  again at the next render.
- **An unpinned reference row hands it to the rule.** Where the reference is
  undefined (the point stored `-1`, or a step of the second list above took
  the reference row off the track or turned it `out`), or its row is not
  pinned, a render runs the rule over the `in` rows and sets the bitmap and
  the reference together. `evaluate_rendering_bitmap` renders the bitmap
  again not only where the track has none but also where the reference row is
  unpinned and the rule picks another row, and where the bitmap names no row
  and the rule picks a row (above). Where the rule finds no eligible `in` row,
  no render replaces the bitmap, which stands with its reference. Unpinning the held reference's row
  (`unpin_verdicts`) where the rule picks another row keeps the bitmap and
  `TrackPayload::reference` until the render replaces them, and clears every
  row's scores against the bitmap, since they were read against a bitmap that
  is about to be replaced: the bars judge nothing in that step, its report
  says `UnpinReport::bitmap_pending`, a commit before the render writes the
  old bitmap with the row it is the render of, and `verdicts_if_unpinned` proposes nothing
  for the held reference's row, whose `1` against its own render says nothing.
  The payload marks the kept bitmap `TrackPayload::bitmap_pending`, and
  while it is marked and no pin holds the reference again
  (`EditableTrack::bitmap_pending`), no row is scored against it: each row's
  `reason` is `BitmapPending`, a plain `evaluate` scores none, and the next
  `evaluate_rendering_bitmap` renders whatever the rule picks. Pinning the
  reference's row again (`pin_verdicts`, `set_verdict`) ends the wait and
  clears the mark, since the bitmap is that row's render, so a later unpin of
  that row decides afresh from the rule's pick; every render clears it too. The
  next evaluation renders the bitmap from the rule's pick, scores every
  row against it and judges them. While the reference row is unpinned the
  reference follows the rule's pick at every evaluation that renders, so it
  differs from the pick between such an unpin and the render, as well as at
  the loop's exit below.
- **The evaluation follows the pick its own repaint moves.** In
  `evaluate_rendering_bitmap`, where the repaint after the scores moves a
  verdict, the rule is run again over the rows still `in`; when its pick is
  then another row and the reference is not held, the bitmap is rendered from
  that row and the rows are scored and judged again. The loop stops when a
  repaint moves nothing, when the bitmap needs no move, or when the pick
  returns to a row the bitmap was already rendered from since the last step:
  the bitmap then stays where it is and the pick is on another row. That and
  the wait between an unpin and its render (above) are the two cases in which
  an unpinned track's reference and pick differ, and the next step reads it
  afresh. A track carrying a `RepaintMark` is read
  without repainting unless its bitmap moves; the mark records the rows the
  bitmap has been rendered from since the step, so a chain of evaluations
  cannot move it back and forth. `EvaluateReport::turned_in` and `turned_out`
  count the call's net change, from the track it was given to the one it
  returns.
- **A track no `in` row can hold the reference is judged against a bitmap
  for judging.** The bars judge one comparison, each row's score against a
  bitmap, and a render needs two `in` rows with a keypoint. So where a step
  turns every row `out` (a bar no row clears, or an unpin of every row under
  such a bar), the bitmap goes with its reference row, and without more no
  row could be scored again and loosening a bar could bring none back. Where
  the track has no bitmap and the render from the `in` rows gives none,
  because fewer than two of them carry a keypoint (both ways of rendering,
  from the evaluation's tile and on their own, apply that rule alike, so a
  track with one `in` row gets the same bitmap whichever runs) or the rule
  finds none of them eligible, `evaluate_rendering_bitmap`
  renders a **bitmap for judging** instead (`TrackPayload::bitmap_for_judging`):
  the render of the rule's pick among every row that carries a keypoint, `in`
  or `out`. Where the rule finds no row eligible there is none, and no row
  is scored. Every row is scored
  against it and the bars judge those scores as any others, including the row
  it is the tile of, which scores about `1` against its own tile and is not
  set aside as a held reference's row is, so a loosened bar always turns that
  row `in`. It is a judging
  aid, not a reference: it names no row (`TrackPayload::reference` is
  `None`), a step that turns rows `out` leaves it in place, a step that moves
  or removes a row (`sight_observation`, `split`, `delete_image`) drops it,
  since it can be that row's tile, and a commit
  treats it as no bitmap (`TrackPayload::committable_bitmap`), so a commit is
  refused with `TooFewObservations` while fewer than two rows are `in`, and
  with `NoBitmap` where rows are `in` again but no render has replaced it yet
  and the reconstruction stores bitmaps; into one that stores none it writes
  the point with no reference observation. While fewer than two `in` rows
  carry a keypoint it stands; once two do, the next render (in the same call,
  where the repaint turned the rows `in`) replaces it with a bitmap rendered
  by the usual rule. An unpin on such a track reports no `bitmap_pending`,
  even where its repaint turned rows `in` and the next render will replace
  the bitmap, since that bitmap was never the track's patch.
- **Tracks built on the bench start with pinned rows.** A track built on the
  bench starts with no reference and takes the rule's pick at its first
  render. The row a cluster starts from (`create_cluster`), the rows Track at
  Pixel adds (it sets every sighting `in` and pinned) and a row
  `sight_observation` places are pinned, so a pick that lands on one of them
  is held from then on, and on a Track at Pixel track the bars judge none of
  its rows until the person unpins them. Whether these builds should set
  their rows `in` unpinned, or whether only a person's pin should hold the
  reference, is undecided ([../../drafts/sharper-patch-bitmap.md](../../drafts/sharper-patch-bitmap.md)
  § "Part 8: the reference on the bench").
- **Set as reference.** `set_reference` makes a row that is `in` and has a
  keypoint the reference and pins it. A bitmap that is not that row's render
  is dropped with the reference kept (`drop_stale_bitmap`), every row's score
  against it is cleared, and the next render renders it from the row and
  scores every row against it. Every step that drops the bitmap clears the
  scores read against it the same way: sighting the reference row elsewhere,
  a repaint that turns the reference row `out`, a split that takes it off and
  deleting its image. It is
  refused at the cluster stage, for an `out` row (`TrackEditError::NotIn`) and
  for a row with no keypoint (`NoPlace`). Pinning a row by itself
  (`pin_verdicts`) does not make it the reference.

This is the rule every other render follows for a defined reference
([../patch/reference-view.md](../patch/reference-view.md) § "The stored
bitmap"), with the pin as the bench's way to say whether it is still held.
`evaluate_rendering_bitmap` takes the held reference's tile, or the rule's
pick's, from the evaluation's own tiles where it reuses them, so it gives
what the separate calls give, and it repaints after the scores against the
new bitmap are read, so the bars judge the scores the track comes back with.

A pick only the viewer's display render made (a point the file stores at
`-1`) reaches the bench as the track's reference and is held the same way. It
is the rule's pick on the file's track, so holding it is the same as the bench
having set it from the rule; a commit saves it like any other reference the
bench holds, which makes it the point's own, while a point that is not
committed keeps saving `-1`.

**The rule's pick and the reference in use.** Every evaluation runs the
rule over the `in` rows and writes each row's standing
(`TrackMeasurement::reference_view`): what the rule would pick from the
current readings. The reference in use is `TrackPayload::reference`, the row
the bitmap is the render of. Track View's *Reference* column marks both: the
reference row green where it is the rule's pick, red where the rule picks
another row, which is marked in its own cell, with no fill where the rule
picks no row, and only the pick where the track has no reference. The wire's `reference_observation` names the reference in use and
`reference_view_observation` the rule's pick
([../../gui/track-view.md](../../gui/track-view.md),
[../../gui/mcp-server.md](../../gui/mcp-server.md)).

A commit writes `TrackPayload::reference` as the point's reference
observation, with or without a bitmap: with one, it is the row the bitmap is
the render of; with none (a reconstruction that stores no bitmaps), it is the
reference the track carries. A commit of a track whose reconstruction stores
bitmaps but whose payload has none is refused (`CommitError::NoBitmap`): the
column needs a row for the point, and the refusal keeps a committed bitmap and
its reference in agreement.

## The steps

### Putting a point on the bench

`create_track` reads the point through the reconstruction's overlay and builds a
track-stage track from it with `track_of_point`, then puts it on the bench under
a minted label. `track_of_point` is the track alone, with no bench and no label,
which [`refit_points`](refit-points.md) builds for every point. The track is
the point's own patch frame, bitmap with its reference
observation (read with or without a bitmap), colour and keypoints, its
origin set to that point, and every observation `in` and **pinned**. A
reference the display render alone picked is marked
(`TrackPayload::display_only_reference`): a commit writes it like any
reference, and a save writes it as no reference (`-1`), as a save of the
reconstruction does, until the track's reference moves to another row. The
point's observations are ones a reconstruction already decided on, so they stand
as that decision until a person hands them to the bars with `unpin_verdicts`;
an evaluation's repaint does not move them. **Nothing is recomputed**
(`stored_measurement`). Where the reconstruction stores the observations'
readings ([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md)
§ "Observation readings"), each measured row carries what its render recorded:
its self-similarity radius and ellipse in grid px (with no image-px or patch
form, which the next evaluation fills), its viewing angle, tilt direction and
zoom, and its plain and blur-matched scores against the bitmap
(`plain_zncc`, `blur_matched_zncc`) as the `float32` columns hold them. Where
it stores no readings, or a row's score was not read, the blur-matched score is
`observation_confidence` read back out of its byte scale, with no plain score
beside it, which is what a commit writes there. Every other measurement an
evaluation would produce is left unmeasured, and committing the untouched track
writes the same rows again, so the commit changes nothing.
In a reconstruction that holds patch surfaces the track also carries the
point's patch surface, stated against its stored frame (§ "The patch
surface").
The bars judge the stored score from the start, and with no localizer reading
(`seed_shift_px`) the shift bar does not judge a row until the first
evaluation; every row arrives pinned, so nothing moves its verdict until a
person unpins it. So putting a track on the bench and doing
nothing shows the numbers the reconstruction already holds plus the verdict
column, with one exception: a point stored at `-1` whose bitmap names no row
has that bitmap rendered from the reference-view rule's pick at the first
evaluation that renders where the rule picks a row, and its rows are scored
against that render (§ "The stored bitmap's reference").

A `sift_files` reconstruction is put on the bench like any other: inspecting a
track is allowed everywhere, and it is the commit that refuses to write one
back. Such a track has no patch frame, so the evaluation, the fit and a
downgrade refuse it too, each naming the conversion to embedded patches as the
way to get one. The viewer goes further and makes the whole bench of a
`sift_files` node view-only ([`../../gui/bench.md`](../../gui/bench.md) § "A
view-only bench").

### Starting a cluster

`create_cluster` puts a new cluster-stage track on the bench with one
observation, which is also its reference and is `in` and pinned: it is what the
person pointed at, so no evaluation turns it out however it reads. The seed is a pixel with a
half-width in pixels (`ClusterSeed::from_pixel`, for the patch every detector
missed, where nothing says how large the patch is so the caller names it) or a
`.sift` feature with its own position and shape (`ClusterSeed::from_feature`).
The cluster takes the default radius, which is the refinement kernel's own, and
a pixel seed's shape is sized against that radius, so the patch spans the pixels
the gesture asked for. The seed's image stem is carried because the label is
minted from it.

### Growing and judging

`add_observation` appends an `out` observation, unpinned, with a cluster seed
at the named pixel. The evaluation that first measures it turns it `in` when it
clears the thresholds, through the repaint every evaluation makes (§
"Evaluating"). Rows a descriptor search, a geometry search or the far-field
sweep add arrive the same way. The shape defaults to the reference observation's own, so a pixel
gesture on a track that already has a scale needs no radius prompt and lands at
that track's size. With no reference to copy it is the identity, which is one
pixel to the keypoint-frame unit: a patch of `[-radius, radius]` pixels, and
what a track with nothing to say about its own scale is worth.

**At the track stage the named pixel is also the observation's keypoint.** The
track slot is written with a keypoint at that pixel and nothing measured, which
is what `sight_observation` writes for a sighting placed by hand. The pixel a
person clicked, or a search placed, is then where the sighting is: an evaluation
measures from it, and once the observation is `in` a commit can write it without
a fit first. An observation with no keypoint is one a commit refuses, so without
this a person who had pointed at the sighting would have to run a correlation
they did not ask for before the track could be written. The cluster seed is
written too, at the same pixel and with the same shape, because the track stage
keeps no shape of its own per observation and a descriptor search run from that
row warps the one it carries. At the cluster stage the step writes the seed
alone: a cluster has no keypoints.

`set_verdict` sets one verdict **by hand** and pins it. Setting the verdict an
observation already carries still pins it, which is a change when it was not
pinned. `unpin_verdicts` is the way back, for one row or many in one step: it
clears the pins of the named rows and then paints the bars' verdicts onto every
unpinned row, as `apply_thresholds` does, so the rows it hands back are decided
together, best score first and one `in` per image. Unpinning them one at a time
would decide each while the others were still pinned: of two rows of one image,
the first unpinned would take the image from the other still pinned `out`,
whichever scored better. An observation nothing has measured keeps its verdict.
An unpin none of whose rows is pinned changes nothing and reports
`changed: false`, so a caller pushes no version for it. `pin_verdicts` is the
inverse: it pins each named row that is not pinned and keeps its verdict
exactly as it is, painting nothing, so the verdicts the bars gave are fixed as
they stand and later evaluations and paintings leave them alone. Since no
verdict moves, the track keeps its one `in` per image. A pin of rows all pinned
already changes nothing and reports `changed: false`; like the unpin it refuses
an index past the end and counts a repeated index once.

The pin of the row that holds the track's reference also holds the reference
(§ "The stored bitmap's reference"): unpinning that row hands the reference to
the reference-view rule at the next render. Where the rule picks another row,
the unpin clears every row's scores against the bitmap and keeps the bitmap
until the render replaces it, so the bars judge nothing in that step
(`UnpinReport::bitmap_pending`) and the evaluation that follows renders,
scores and judges. The report also says `bitmap_pending` where the unpin's
repaint turns the reference row `out`, which drops the bitmap; it does not
while a pinned row still holds the reference, whichever row was unpinned. `set_reference` makes a row
the reference and pins it. Pinning a row with `pin_verdicts` does not make it
the reference.

```rust
use sfmtool_core::bench::pin_verdicts;

let every: Vec<usize> = (0..track.observations.len()).collect();
let (track, report) = pin_verdicts(&track, &every)?;   // fix the bars' verdicts
println!("pinned {}", report.pinned);
```

`apply_thresholds` paints the proposed
verdicts from the stored measurements onto the unpinned observations, and
leaves a pinned one where it is. An observation nothing has measured at the
track's current stage is left alone: there is no proposal to apply. An
observation that *was* measured and failed is turned `out`, because a measured
refusal is something the person should see.

The painting cannot produce a track that observes an image twice. It walks the
observations best score first, and where several unpinned sightings of one image
would pass, the best takes the `in` and the rest are turned `out`.

**One function judges every bar.** `bar_checks` says, per bar of the
thresholds, whether one observation's reading passes it, fails it, or was not
judged, and returns `None` for an observation nothing at the stage has
measured: at the cluster stage one with no whole-patch ZNCC, and at the track
stage one with no blur-matched score against the bitmap. A row the keypoint
localizer could not read (§ "The reference view") but that has a score is
judged: it has no `seed_shift_px`, so the shift bar does not judge it, and
the other bars judge the readings it has. A bar
does not judge a reading that is not there, and the middle bar at `0` judges nothing; a reading nobody judged clears
its bar. A `NaN` reading fails. The thresholds propose `in` for an observation
exactly when no bar fails it (`BarChecks::clears_every_bar`) and its image is
free, so the painting, `unpin_verdicts`, an evaluation's repaint, and a
viewer that colours each reading by its bar all read the same judgement, and a
reading shown as passing cannot sit on a row the painting turns out for that
reading. `BarChecks::failed` counts the bars that fail, which a viewer orders
rows by. The projection bar judges `reprojection_error` where the track carries
one and `projection_offset_px` before it does, and is not judged at the cluster
stage, which has no point to project.

`verdicts_if_unpinned` is what the thresholds propose for every observation
whatever the person decided: for an unpinned one the verdict `apply_thresholds`
gives it, and for a pinned one the verdict `unpin_verdicts` of that row alone
would give it. That second case judges the one row as
though it were unpinned while every other pin stands, so the row takes its
image's `in` only when no pinned `in` sighting of that image holds it and no
unpinned sighting of that image that the painting takes scores better. A
viewer sets it beside the verdict to show where a hand has ruled against the
bars. It runs the painting once per pinned observation over the same track
rather than over a copy, which costs a sort per pin and no clone of the
patch bitmap.

```rust
use sfmtool_core::bench::{bar_checks, verdicts_if_unpinned, BarCheck};

let proposals = verdicts_if_unpinned(&track);
let checks = bar_checks(&track.observations[0], track.stage_kind(), &track.thresholds);
if let Some(checks) = checks {
    let red = checks.min_zncc == BarCheck::Fail;
}
```

### Splitting

`split` moves the named observations off one track into a second track beside it
on the bench, labelled `<parent>-split`. The observations are **named
explicitly**, by index, rather than read off the verdicts, because `out` says a
sighting does not belong *here*: a sighting the localizer refused and one that
belongs to the track next door are both `out`, and a verdict cannot say which of
them the new track should take. The moved observations keep their verdicts,
their provenance and both stages' measurements. The second track has no origin,
so a commit of it creates a point while a commit of the first still replaces the
one it came from. The first track's `TrackPayload::reference` follows its row
past the rows taken; where the reference row itself is taken, the first track
drops its bitmap and its reference (§ "The stored bitmap's reference"). An
empty list, or every observation, is refused: neither leaves two tracks.

**The second track is a cluster.** A split is the step for a track that is two
surfaces, and the half being taken off is a set of sightings that agree with
each other and not with a 3D hypothesis fitted to both; carrying that hypothesis
onto it would state as fact the thing the split is questioning. So a
track-stage half is put down to the cluster stage by the same downgrade
`set_stage` runs, which is why `split` takes the reconstruction: the downgrade
projects the frame through each observation's camera. The first track keeps its
stage, its origin and everything it was.

**A half whose every row is `out` still splits.** The rows a person cuts off are
usually the ones the thresholds just rejected, so the common case is a half with
no `in` observation in it at all. The cluster it becomes needs an observation to
cut its template around, and that reference is a **seed and not a judgement**:
the downgrade takes the `in` observation the patch is largest in where there is
one, and otherwise the largest of whatever the half carries, verdicts and all.
The verdicts travel with the rows either way. Only a half with no seed anywhere
in it is refused, with `StageError::NoReference`.

### Duplicating

`duplicate` puts a copy of one item on the bench beside it, labelled
`<label> copy` through the bench's own collision rule, and returns the label the
copy took, since the copy is usually the thing about to be worked on.

**What a second patch over neighbouring ground is started from.** A patch slid,
turned and sized until it covers one piece of surface is most of the work of
covering the piece beside it, so the copy carries everything that describes the
geometry and the judgements made about it: the stage and all of its data (the
patch, the patch bitmap, the cluster's template and its radius), every
observation with its keypoint, its seed, its shape, its verdict and its pin, and
the thresholds. The measurements come too, because they were read against this
geometry and still describe it -- and the moment the copy is moved, the steps
that move it drop the ones that no longer hold.

**The copy has no origin**, and that is the whole of the difference between the
two items. An origin is what makes a commit *replace* a point; a copy is a new
patch over new ground and has to create one, or the second commit would delete
what the first wrote.

### Dropping the out observations

`EditableTrack::drop_out_observations()` is the track with its `out`
observations dropped and its `in` ones kept, each with its place, verdict, pin
and measurements. It is what Track View's Surface Tiling Mode makes of a
duplicate, once the copy's verdicts are handed back to the thresholds and
judged, before it is moved
([`../../gui/track-view.md`](../../gui/track-view.md) § "Surface Tiling
Mode"): the rows refused for the patch the copy came from are refusals about
that ground, not about the ground the copy is moved to.

It shares its bookkeeping with `delete_image` (§ "When an image is deleted"),
asking by verdict where that asks by image and renumbering no image: a
cluster's reference follows its observation, and one that was `out` is
pointed at the first observation left with its template dropped; a
track-stage `TrackPayload::reference` follows its observation, and a bitmap
whose reference row was `out`, or a bitmap for judging, which names no row, is
dropped with every score read against it; the origin is left alone. It returns
where each observation went, as `delete_image` does, and `None` for a track
with no `out` observation. A track whose every observation was `out` comes
back with none, and refusing to keep it is the caller's choice.

### Placing, sizing and turning by hand

Eight steps put a person's own hand on the track's geometry, and they are the
steps behind the bench handles of both panels
([`../../gui/multi-panel-image-browser.md`](../../gui/multi-panel-image-browser.md)
§ "The bench layer";
[`../../gui/viewer-3d-bench-layer.md`](../../gui/viewer-3d-bench-layer.md))
and the wire's eight patch tools.

**Four verbs, no two of them synonyms.** `translate` moves the centre, `resize`
changes the half-length, `spin` turns the square about its normal and `tilt`
turns the normal itself. Each word is said once along the path: a step sits in
`sfmtool_core::bench` and takes an `&EditableTrack`, so it is `tilt_patch`, the
enclosing namespace carrying the rest; nothing is called `bench_track_frame`,
and the gestures need no third noun. The geometry alone is the **patch frame**,
never shortened to bare `frame`: the
[`OrientedPatch`](../../../crates/sfmtool-core/src/patch/cloud.rs) type and
`TrackPayload::patch_frame`.

**At the track stage a track has one patch and every observation is a view of
it**, so the gestures over the outline are gestures over *the patch*: it slides,
resizes and turns, and each photograph shows where it lands. That is what makes
them worth having -- a patch can be worked until it covers the piece of surface
a person means. The cluster stage has no shared geometry at all, only one affine
shape per sighting, so there each gesture is that sighting's own.

**A keypoint marks where its photograph sees the patch's centre.** The
track's position *is* the patch's centre, and a keypoint is where one
photograph sees it. A gap between a keypoint and the centre's projection means
that photograph sees the patch **slid across its line of sight** until its
centre sits on the keypoint's ray, at `q_i`, the point where that ray meets the
plane through the centre facing that camera
(`OrientedPatch::anchored_at_keypoint`, [patch-cloud.md](../patch/patch-cloud.md)).
The slid patch keeps the patch's axes and size, so it is a parallel copy of the
patch, in general off its plane. The slid patch is the square that
photograph shows, with the perspective the photograph really has. Its
projection is what the viewer draws over the photograph, what a pointer on that
outline is read against, and what the view's tile is cut through: the tile
through `OrientedPatch::seen_at_keypoint`, and the hand edits through
`OrientedPatch::anchored_at_keypoint`, which gives the same patch. Where the
keypoint's ray points at or past a right angle from the line of sight to the
centre, which takes a field of view wider than a right angle, as a fisheye
has, or a centre behind the camera, there is no slid patch: the tile and
the outline are the patch as it stands, and a hand edit through that sighting is
refused as `NoProjection`. So
the outline, the reading and the tile are one square
([`../../gui/multi-panel-image-browser.md`](../../gui/multi-panel-image-browser.md)
§ "The handles").

**A step that keeps the centre keeps every keypoint, and a step that moves it
carries every slid point.** A spin, a tilt and a resize about the centre leave
the centre where it was, and `q_i` is worked out from the keypoint each time, so
they move no keypoint at all. A translation moves the centre by a displacement
`d`, and so does a resize from an edge, which moves the centre because it holds
the far one; each sighting's slid point moves with the patch, so with `P_i` the
image's projection the keypoint becomes `P_i(q_i')`, with the slide's move
`o_i = q_i − c` read on the patch as it stood before the step and carried with
it, less its part along the new line of sight `v_i'` from the camera to the moved
centre: `q_i' = c + d + o_i − v_i'·(o_i·v_i')` (`OrientedPatch::carried_slide_center`). That point is in
the plane facing the camera through the moved centre, so the moved patch slid
onto the new keypoint is the carried square exactly. Under every patch step a sighting that has
never been localized has no slid point and takes `P_i(c')`, the projection of
the centre as the step leaves it. A keypoint the slide refuses has no `q_i`:
under a step that keeps the centre it keeps
its keypoint, and under one that moves the centre it is left with no keypoint
and `Unmeasured::NoProjection` as its reason, as is one whose carried point no
longer projects into its photograph. That is the truth about it. Carrying
`q_i + d` instead would leave the redrawn slid square off the carried one by a
rescaling of `o_i·v_i'` along the ray: 0.13 px at an edge at the 95th percentile
on the Seoul bull with 50 px gaps and a drag of one patch width, 1.2 px on Kerry
Park's fisheyes.

Neither turn moves a keypoint. `spin_patch` and `tilt_patch` are two steps
because they are two different statements with different limits: a spin keeps the plane and the face
and changes only which way up the square sits, so it has no cap, while a tilt
changes which way the surface faces and is stopped `MAX_TILT_DEG` from any
observation. Both read the observations' cameras, to place a sighting never
localized at the centre's projection.

**`translate_patch` moves the patch by `by`**, read on the patch's **own
orthonormal axes** `[u, v, n]` in scene units. `u` and `v` slide it across its
own plane and `n` moves it along its outward normal -- the one direction no
photograph can name, a sighting saying which ray the patch lies along and
nothing about how far down it the surface is -- and a **mixed** `by` does both
at once. One step for the two, because they are the same body with a different
displacement: what differs is only how the sightings *look* afterwards. Along
the plane they all move by the same amount in their photographs; along the
normal the plane travels with the patch and they move by *different* amounts,
and that spread is the parallax the old depth was wrong by. `u` and `v` are unit
vectors and the half-extent is stated separately, so `by` is in the world's own
units rather than in half-lengths.

**Every** observation's slid point is carried by the displacement: its
keypoint becomes `P_i(q_i')`. The move says where the patch is, and each
photograph still sees the patch slid by about the same amount. A
sighting that has never been localized takes `P_i(c')`; one with no `q_i`, or
whose carried point no longer projects, is left with no keypoint and
`Unmeasured::NoProjection` as its reason. The axes, the normal and the size are
untouched. Nothing is pinned: where the patch is
says nothing about whether any sighting belongs to it.

**Given a masked-plane fit's cell positions, an observation in an image of
the fit is placed where its photograph shows the place the patch moved
to.** Carrying a
keypoint is right where the surface is the patch's plane and the poses are
right: the carried keypoint is the projection, through the view's pose, of a
point of the plane. A patch laid beside another is one patch width away,
where a curved or bent surface has left the plane, and the poses of a
reconstruction that is still being solved are not yet right. The
masked-plane normal reads a square three patch widths across and, asked to,
reports where each of its views' photographs shows each cell of that square
([masked-plane-normal.md](masked-plane-normal.md#the-cells-positions-in-the-photographs)).
Those positions are measured in the photographs, on the surface as it is,
so they hold where a carried keypoint does not. `cells` is that report,
`MaskedPlaneFit::cell_positions_view` of a fit of this patch, or of a patch
beside it whose read square holds the place, and with it:

- **A row of the positions is matched to an observation by its image**
  (`MaskedPlaneFit::cell_position_images`), not by the index the
  observation had when the fit read the track: the `in` observation in the
  row's image, or the only observation there where none is `in`
  ([masked-plane-normal.md](masked-plane-normal.md#reading-the-positions-at-a-place),
  "Reading the positions for a track"). So the positions are read rightly
  for a track whose observations were reordered, removed or added since
  the fit, as a copy with its `out` observations dropped is. Neither the
  keypoints nor the patch frame are compared with the fit's: a position is
  a place in a photograph, which a later turn, resize, move or fit of the
  track does not change.
- **The place is named by one observation's carried keypoint.** The
  pixel that observation's keypoint is carried to is a pixel of its
  photograph, and the place is what that photograph shows there. It is
  carried, so it keeps that pixel. The placed keypoints are only as right
  as that carried keypoint, since each is where its photograph shows the
  place it names.
- **An observation can name the place where a row of the positions is of
  it, it is `in`, and it has a keypoint that the move carries to a
  pixel.** An `out` observation names no place: the bars or a person
  turned it `out`, so the track does not take its keypoint for a sighting
  of the patch. Only a keypoint names the place. An observation that was
  never localized has none, and neither has one the move leaves with none,
  because the slide refuses its keypoint's ray, its carried point does not
  project or the reconstruction cannot name its image
  (`Unmeasured::NoProjection`). The move gives a sighting never localized
  the projection of the moved centre, which is a pixel from that
  observation's pose and not from its photograph, so keypoints placed from
  it would be only as right as that pose, and the positions are for a
  reconstruction whose poses are not yet right.
- **The fit's reference names the place where it can, and otherwise
  another view of the fit does, chosen as the fit chooses its
  reference.** The first choice is the observation in the image of the
  fit's reference, the first row. Where it cannot name the place (the
  track has no observation there, it is `out`, or it has no keypoint the
  move carries), the choice is made among the other observations that can,
  by the rule the masked-plane normal picks its reference by
  ([masked-plane-normal.md](masked-plane-normal.md#the-views)), applied to
  those observations alone: each one's unit direction from the patch's
  centre to its camera's centre is taken, their mean is the mean viewing
  direction, and the observation whose direction is nearest it in angle is
  chosen, ties to the earlier observation in the track's list. The step
  calls the fit's own function for it (`reference_among`). Three things
  about it are fixed here, since the fit ran on another track value:
  - The mean is taken over the observations that can name the place, as
    the fit takes it over the views it may read, and not over every `in`
    observation of the track. On two such observations each is as near the
    mean as the other, so rounding or the earlier place in the list
    decides, as it does for the fit's reference on a track of two views.
  - The centre is the patch's as the track is given to the step, before
    the move, and the patch's normal stands in for a mean that cancels, as
    the normal the fit starts from does there.
  - An observation with no direction (its camera's centre is at the
    patch's centre) is not chosen, as the fit reads no such view. A patch
    at infinity has every camera along the reverse of its bearing, so
    every direction is the same and the earliest observation that can name
    the place is chosen.

  The choice reads the track, the reconstruction's poses and which images
  the positions have rows of. It reads nothing the fit computed, so the
  positions carry nothing more for it.
- **Each other observation a row is of, with an answer at the place, takes
  it as its keypoint**
  (`MaskedPlaneCellPositions::at_pixel`,
  [masked-plane-normal.md](masked-plane-normal.md#reading-the-positions-at-a-place)):
  where its photograph shows the place of the surface that the naming
  observation's shows at that pixel. Where another view names the place,
  the observation in the reference's image is one of these: an `out` one
  there, or one never localized, is placed from the reference's row as any
  other row's is. An observation with a keypoint and one with none are
  placed alike. A keypoint so placed is judged against its photograph as a
  carried one is, and turned `out` and unpinned where it is off it.
- **Everything else is carried, as with no `cells`:** an observation in no
  image of the fit, and one with no answer at the place, which
  is so where the place is outside the fit's read square and where too few
  of the view's cells about it are matched.
- **Where the naming observation's row has no place for the pixel, the
  place has no answer and every keypoint is carried.** The reference's row
  has every cell of the read square, so it has a place for any pixel inside
  it. Another view's row has a cell only where that view matched it, so
  through such a row a pixel inside the read square can have no place:
  too few of the row's cells about it are matched. The positions are then
  used and place nothing: `cell_positions` is `Used`, `from_cells` is `0`,
  `naming` is the observation that was chosen, and the track is the one
  the step gives with no `cells`. The step does not then try the place
  through another view: the choice of the naming observation is made
  before the positions are read at the pixel and is not made again.
- **Nothing else changes.** The centre moves by `by` on the patch's plane,
  and the frame, the rule for verdicts and pins, the dropped measurements
  and bitmap and the refusals are those of the step with no `cells`. The
  keypoints placed from the cells are sightings of the place of the surface
  on the naming observation's ray, which where the surface has left the
  plane is not
  the moved centre; `fit` on the moved track triangulates the centre from
  them. The same holds for a `by` with a part along the normal: the placed
  keypoints are sightings of the surface, not of a point the move lifted
  off it, so a caller that moves a patch off the surface to keep it there
  gives no `cells`.
- **The report counts them and says which observation named the place.**
  `from_cells` is how many keypoints were
  placed from the cells, and `cell_positions` is `CellPositionsUse::Used`.
  `Used` with a count of zero says the place had no answer, or that the
  move was too small to change the track (`changed` is `false`), which
  writes no keypoint. `naming` is the observation whose carried keypoint
  named the place, as a `NamingObservation`: its index in the track's
  list, its image, and `reference`, which is `true` where that image is
  the one of the fit's reference and `false` for another view of the fit,
  whether a drag was through it or the step chose it. It is given whenever
  `cell_positions` is `Used`, for a place with no answer too, and for a
  move too small to change the track, where it is the observation whose
  keypoint would name the place; it is `None` otherwise.
- **Positions that cannot be read for the track place nothing.** That is
  so where their rows are not one of every cell per image, where two rows
  are of one image, and where two `in` observations of the track are in one
  image of the fit. Then
  every keypoint is carried, and `cell_positions` is
  `CellPositionsUse::Ignored` with the reason, as the masked-plane normal
  ignores a per-cell state that does not fit and says why. It is not a
  refusal: the move a caller asked for is still the right move, and the
  carried keypoints are what the step gives with no positions. A caller
  that needs the positions used reads the report.
- **Positions whose place no observation can name place nothing.** They
  are ignored as ones that cannot be read are: the move is the one with no
  positions, a sighting never localized taking the projection of the moved
  centre, and `cell_positions` is `CellPositionsUse::Ignored` with one of
  two reasons:
  - ``no `in` observation of this track is in the image of the fit's
    reference``, where no row of the positions is of an `in` observation of
    the track: none is in the reference's image, and none in the image of
    another view of the fit, which would otherwise name the place.
  - ``no `in` observation of this track in an image of the fit has a
    keypoint that names the place``, where rows are of `in` observations
    and none of those can name the place: each was never localized, or the
    move leaves it with no keypoint, or, among the views other than the
    reference, it has no direction from the patch's centre.

  A move too small to change the track carries no keypoint, so it reports
  the first reason as a move does and the second where none of those
  observations has a keypoint.

With `None` every keypoint is carried, and nothing of the positions is
read.

**A sighting a patch step moves off its photograph is turned `out` and
unpinned.** Off means a keypoint outside `[0, width) x [0, height)` or no
keypoint at all. A step moves a sighting when it changes its keypoint, drops
it, or gives it one it did not have -- a sighting never localized placed at
`P(c')` is moved -- or when the centre moves under a sighting never localized.
The keypoint is kept, so the row still says where the patch went, but it names
no place on the photograph, and a `.sfmr` file refuses it; a pin, even an `in`
one a person set, was a ruling on a place the sighting has left. A row turned
out this way has its reference-view standing restated as a painting's would be.
**A sighting the step does not move keeps its verdict and its pin**, whether or
not its keypoint is on the photograph. So a spin, a tilt and a resize about the
centre change no localized row's verdict or pin, and they keep each such
keypoint without reading its image, so an observation whose image the
reconstruction cannot name keeps its keypoint too.

Two refusals, each attached to the part of `by` that earns it. A **bearing**
(`w == 0`) has its moved centre renormalized, which leaves every corner the
direction it was, so a tangential `by` is carried like any other; a `by` with a
**normal** part is refused as `TrackEditError::AtInfinity`, a direction patch's
normal being its own bearing, so there is no line standing off it to move along.
A `by` that is not finite, or whose length is not (`(1e300, 0, 0)`), is refused
as `BadDisplacement`, the way a pixel that is not one is refused as `BadPixel`;
a moved centre whose squared distance from the origin is not finite is refused
as `BadPlace`.

**`translate_patch_to_pixel` is that step named as a pixel.** A person dragging the
outline in a photograph names a place by pointing at it, so the pixel is read
against the square drawn there: its ray meets that square's plane, which is
parallel to the patch's, and the offset of the meeting from that square's
centre, read on `u` and `v` alone, is the `by`
`translate_patch` is then given. **`Viewpoint` says which square that is.**
Through `Viewpoint::Observation` it is the patch slid onto that sighting's
keypoint's ray, centred at `q_i`, so the move carries `q_i` onto the pointer's
ray and that sighting lands under the pointer, while every other sighting's slid
point moves with the patch. A keypoint the slide refuses names no square, and
neither does a pointer whose ray meets the square's plane behind its camera; the
drag is refused as `NoProjection`. Given `cells`, the observation the drag
is through names the place, in place of the fit's reference, where it can
name it as `translate_patch` says: a row of the positions is of it, it is
`in`, and it has a keypoint the move carries. The place
is what its photograph shows at the pixel, it keeps the pixel, and the
fit's other views, the reference among them, are placed from the cells
there, so the sighting still lands under the pointer. Through any other
viewpoint, an `out` observation, one in no image of the fit and one with no
keypoint among them,
the place is named as in `translate_patch`, by the fit's reference where
it can and otherwise by the view that step chooses, and the
observation the drag is through is carried onto the pixel and not placed
from its row. Where no observation can name the place, the
positions are ignored as `translate_patch` ignores them. An image
the track has no sighting in draws the patch as it stands (the viewer's ghost
outline), so through `Viewpoint::Image` the patch's own centre lands under the
pointer; any image with a camera is accepted, one the track observes included,
the variant saying only that no keypoint anchors the square. There is one implementation of the move and every form reaches it, and
the report carries the observation when there was one and the image either way.

**`sight_observation` places one sighting**, and one only. At the track
stage it writes that observation's keypoint -- the pixel a commit writes and the
place every reading is anchored at -- and at the cluster stage it re-seeds the
observation at that pixel with the shape it is being read at, because a person
moving a cluster's mark is saying where that patch is and not how large it is.
Either way **every measurement read at the old pixel is dropped**: the
scores against the bitmap, both distances, the reprojection residual, the
self-similarity readings and the reason were all computed for a pixel that is not this
one, and an evaluation recomputes all of them from the track as it stands. **The
observation is pinned**, at both stages: a sighting a person placed is a sighting
they have ruled on, so `apply_thresholds` leaves its verdict where it is rather
than painting over a placement by hand. At the track stage, sighting the row the
bitmap is the render of drops the bitmap and keeps the reference, since the
bitmap was rendered at the old keypoint and the row is still on the track
(§ "The stored bitmap's reference"). Nothing
else on the track moves -- which
is the difference from `translate_patch_to_pixel`, and why the two are separate steps: the
viewer's dot is the translation at the track stage and this at the cluster stage,
unless Track View's *Lock* is cleared, when the track stage's dot is this too.
It is also what a script that really means one keypoint asks for.

**`resize_patch` sizes the patch to one half-length on both axes.** One scalar
and not two, because a patch is square: the stored half-vector pair has
`|u| == |v|` and the tile grid is square with it, so a resize that moved one axis
alone would be a stretched template rather than a larger one.

**`moved_edge` is the discriminator for what becomes of the sightings**, which
is why it is a parameter of the step rather than a convenience left to the
caller. `None` moves **both** edges about a held centre: the centre does not
move, so no keypoint does and only a sighting never localized is placed, at the
centre's projection, and this is the form a caller that knows the size it wants
asks for. `Some(edge)` moves that edge and
holds the **opposite** one, which is the gesture -- a person pulling an edge
expects the other three where the geometry puts them, not the far edge running
away -- so with the dragged edge at `+h` from the centre and the far one at `-h`,
the new half-length `h'` moves the centre by `h' - h` along that edge's own
direction, and every slid point is carried by that displacement, exactly as a
translation's are. The track's position follows the centre. Nothing is pinned either way. A **bearing**
(`w == 0`) with an edge named is handled by renormalizing the moved centre and
dividing the half-length by the same factor, which leaves every corner the same
direction, so the far edge is held there too.

**`resize_patch_to_pixel` is that step named as a pixel**, and it is the gesture
and the **one step that spans both stages**, a pixel being meaningful at either
where a world half-length is not. At the track stage the pixel is read as
`translate_patch_to_pixel` reads one: through a `Viewpoint::Observation` against
the patch slid onto that sighting's keypoint's ray, which is the square that
photograph shows, and through a `Viewpoint::Image` against the patch as it
stands. The offset of the meeting along the dragged edge's axis, read from that
square's centre, gives the half-length `(p + h) / 2` that `resize_patch` is then
handed with that edge. The slid point moves with the centre, so in the image the
edge was dragged in the redrawn slid square has its dragged edge under the
pointer and its far edge where it was, to within the rescaling above, and in
every other image it moves with the patch. At the cluster stage the outline is one sighting's parallelogram, so
only a `Viewpoint::Observation` names one and a `Viewpoint::Image` is refused as
`WrongStage`. The arithmetic is core's rather than each caller's, and there is
one implementation of the resize, so a tool call, a drag in a photograph and a
drag in the 3D viewer cannot resize differently.

**`tilt_patch` turns the patch to face a new outward normal**, and is the
other hand step no pixel can name: a sighting says which ray the patch lies
along and nothing about which way the surface under it faces, so the patch's
orientation is settled out in the world too. The turn is the **least rotation**
taking the normal the patch shows onto the one named -- the rotation about
`n_old x n_new` -- and `u` and `v` are both carried by it, so a tilt adds no
spin about the normal; spin is `spin_patch`'s. Where the two normals are
collinear there is no such rotation to speak of: at zero none is needed, and at
a half turn every rotation about an axis in the patch's plane is equally least,
so the patch's own `u` is taken as the direction the arc leaves in, which holds
`v` and reverses `u` and `n`.

**The centre and the half-lengths do not move, and so no keypoint does.** A
keypoint marks where its photograph sees the patch's centre, and a turn about
the centre leaves that pixel where it was: the photograph now sees the turned
patch slid onto the same ray. A sighting never localized takes the centre's
projection, as under a translation. Nothing is pinned: which way the patch faces says nothing about whether a
sighting belongs to it.

**A tilt stops `MAX_TILT_DEG` from any observation.** With `e_i` the unit
vector from the centre to observation `i`'s camera centre, a normal is *allowed*
when the angle between it and `e_i` is at most that, for every observation,
whatever its verdict. Past it a photograph sees the patch so obliquely that its
tile is a smear of a few pixels stretched over the square, and the correlation
that tile is scored by says nothing. The allowed normals are the intersection of
one spherical cap per observation, so the step walks the great arc from the
current normal toward the one named and stops at the last allowed normal on it,
and a caller held against the limit traces the edge of what the existing
sightings can see. An observation **already** past the cap before the turn
constrains nothing, since otherwise a track that starts outside the region could
not be turned back into it. The report carries the normal asked for beside the
one reached, and names the observation that stopped the turn, so a caller can
say so in its own sentence.

The angle the report states is the arc's own, taken as `atan2` of the sine
against the cosine rather than from the rotation's reading of itself: a turn is
judged no turn below a nanoradian, and an `acos` of a cosine alone cannot
resolve that -- a turn of a nanoradian leaves the cosine `1.0` to the last bit,
and near the half turn the error in a cosine that *is* resolved lands on the
answer divided by its sine. The rotation is built from that arc as well, the
angle about the arc's own axis `n_old x perp`, where `perp` is the unit
direction the arc leaves `n_old` in. A rotation built from the two normals,
with its angle read as `acos` of their dot, turns a patch asked to move a few
nanoradians by nothing where the dot rounds to `1.0`, and gives it `NaN` axes
where the dot rounds a bit over.

A **bearing** (`w == 0`) is refused as `TrackEditError::AtInfinity`, a direction
patch's normal being its own bearing, so there is no normal standing off it to
turn; a `normal` that is not a finite direction, or is too short to name one, is
refused as `BadNormal`, the way a displacement that is not one is refused as
`BadDisplacement`.

**`spin_patch` turns the patch about its own outward normal.** The axes are
rotated as a pair by a rotation whose axis *is* the normal, so both keep their
lengths, the patch keeps its handedness and it keeps the plane and the face it
had; what changes is which way up the square sits. The centre is untouched, so a
spin moves no keypoint; a sighting never localized takes the centre's
projection, as under every patch step.

**`shape_observation` sets one cluster-stage sighting's affine shape**,
which is what a corner drag there hands it: the shape turned about the sighting.
The observation is re-seeded where it is already drawn and its refinement is
dropped, for the reason a move drops one -- the ZNCC, the drift and the status
were the refinement's answer about the shape it was run at. The verdict is
**not** pinned here: a size or a turn is not a ruling on whether the sighting
belongs, which is what a pin protects from the painting.

**What a change to the patch invalidates is cleared.** Every patch step drops
the patch bitmap, the observation it names, and every track measurement but
its keypoint: the bitmap is a sighting's tile over the square as it stood, and
every number beside a keypoint was read over that square and against that
position. Where each sighting sits is not one of those things, so it stays; an
evaluation restores the rest, and `render_bitmap_in_place` or the next fit
renders a new bitmap at the size and turn the patch now has. `render_bitmap_in_place` reads the
photographs and moves nothing, which is why it is not part of the step: the
patch steps take no photographs. The viewer runs it in its live evaluation
([`../../gui/bench.md`](../../gui/bench.md) § "Live evaluation").

**The stage decides which step applies.** `translate_patch_to_pixel`,
`translate_patch`, `resize_patch`, `tilt_patch` and `spin_patch` are the track
stage's and refuse a cluster; `shape_observation` is the cluster stage's and
refuses a track. `sight_observation` and `resize_patch_to_pixel` work at either
and do the stage's own arithmetic.

**A moved bearing that renormalizes to nothing is refused** as
`TrackEditError::BadPlace`, the way a pixel that is not one is refused as
`BadPixel`: it is the one place a step's own arithmetic can leave a centre that
is no place at all.

**A step that would change nothing reports `changed: false`.** The patch steps
hand the track back exactly as it was; the two that **pin** -- a verdict set again
by hand, a sighting placed where it already sits -- still pin, because a pin is
the person's ruling on the row and not the thing the tolerance is about. The
comparison is not exact, and cannot be: a pixel is turned
into a ray, met with a square's plane and projected back, and the round trip
returns the place it started from to within the arithmetic's last bits. An exact
`!=` therefore reads every re-statement of where the patch already is as a move.
So each step judges in the units of the value it moves -- a centre within `1e-6`
of the patch's own half-length, an offset within `1e-6` of that half-length too,
a half-length within `1e-6` of itself, an affine
coefficient within `1e-6` of the shape's largest, a sighting within `1e-3` px, a
turn within `1e-9` rad, a tilt within that same `1e-9` rad of the normal it
already shows -- while the steps that compare a verdict, a stage or a
label compare those exactly, there being nothing to round. What the caller does
with the flag is the caller's: the viewer pushes no version and records the row
that says so ([`../../gui/bench.md`](../../gui/bench.md) § "The wire").

**A pixel is brought inside the photograph it names.** `translate_patch_to_pixel`,
`resize_patch_to_pixel` and `sight_observation` take the nearest pixel of
`[0, width) x [0, height)` -- the sensor's own half-open extent, and the far end
is the largest double **under** the width, a pixel at the width naming a column
the sensor does not have -- and report the pixel that was asked for as
`clamped_from` where it had to move. A patch whose centre is slid until it meets
an extrapolated ray's crossing of its plane lands an arbitrary distance from where
it stood, which is not what a pointer past the edge of the picture or a call
carrying two numbers of its own means. The consequence worth knowing is that a
resize's reach is the photograph: an edge cannot be put where that sighting does
not show it. `clamp_to_photograph` is the rule, public so a caller that holds a
**seed** rather than a gesture can apply it before `create_cluster` or
`add_observation` -- those two do not, because a descriptor search places its
candidates by the warp it found and a warp may put the patch off the edge of an
image that only half holds it, which the reading refuses as `OffSensor` rather
than the step inventing a sighting inside the frame. `translate_patch` and
`resize_patch` take a displacement and a half-length in scene units rather than
a pixel, so they have no photograph to bring anything inside and clamp nothing.

### Searching the SIFT index

`search_descriptors` adds the observations a SIFT index finds. The other
ways an observation reaches a track are the pixel someone pointed at, the point
a track was put on the bench from, and `search_geometry` (§ "Searching by
geometry"); a whole track can also be built from one pixel
([`track-at-pixel.md`](track-at-pixel.md)). The two searches and the
track-at-pixel cascade are the ones that propose several observations at a
time. The descriptor search is a **constellation query**
([`../features/kdf-constellation-query.md`](../features/kdf-constellation-query.md)),
not a lookup of one descriptor: a pixel someone pointed at is an extremum of
nothing, so a descriptor computed there matches nothing a detector produced for
the same surface elsewhere. What is stable is the neighbourhood of detected
keypoints around it, which another view of the same surface carries under a
locally affine warp. So the keypoints within `radius_px` of the observation are
looked up in the forest, the hits are grouped by image, and an image whose hits
agree on a single warp with at least `min_inliers` of them is found.

**The warp is what makes a found image worth anything.** Applied to the
observation's own pixel it gives that image a seed position, and its linear part
applied to the observation's own keypoint-frame shape gives that seed a shape,
so a candidate arrives at the place *and* the size the warp says the patch has
there, whether the observation searched from was a detected feature or a
hand-placed pixel. Because both halves of it are read, and read hardest at the
observation's own pixel, the search hands the query that pixel as the
constellation's centre and takes the query's default warp: a least-squares fit
to the consensus, weighted towards the centre
([`../features/kdf-constellation-query.md`](../features/kdf-constellation-query.md)
§ "Three points find a model; the consensus reports one"), rather than the
three-point model RANSAC drew. Both are the cluster stage's own convention (§ "The cluster
stage's units"), which is what the next evaluation reads at either stage: at the
cluster stage the refinement registers the seed, and at the track stage the
new observation's pixel is also its keypoint (§ "Growing and judging") and it is a row
the reading measures and the thresholds propose a verdict for. The step sets no verdict and moves nothing that was already on the track.
At the track stage that pixel is then corrected against the photograph
(§ "Placing a searched candidate").

**Where the search runs from** is one observation, named by index, and its pixel
is the one everything that draws an observation uses: the track stage's keypoint,
else the cluster stage's refined position or its seed. There is no third source:
the query takes no reconstruction to project the track's point with, so an
observation with neither is refused rather than guessed at. The shape falls
through the same order `add_observation` does: the
observation's own, else the cluster's reference's, else the identity.

**An image the track already names is left alone**, whatever the verdict on it.
`out` may be a decision the person made, and a search does not overturn it; an
unpinned `out` is already on the table. Those images are reported rather than
dropped, and the count of them is in the report's sentence, so "the search found
nothing new" and "the search found nothing" read differently.

**The index's rows are matched to the reconstruction's images by name.** A match
names an image by its row in the index and the observation it becomes names it by
its index in the reconstruction. This step takes no reconstruction, so the caller
that opens a forest matches the two and passes the `SiftIndexRows`
([`../../gui/sift-index.md`](../../gui/sift-index.md) § "Rows and images"). A match
in a row that is no image of the reconstruction is left out of the track and of
the report. A searched image with no row has no keypoint the index knows, and the
search is refused as it is where the radius holds none (`NoConstellation`).

The keypoints are the caller's: nothing here opens a `.sift` file, because a
window already holds every image's keypoints to draw them over the photograph
and a read per gesture would be a second copy of what is on screen. The only
file this step reads is the index, and it reads it as file I/O rather than as
pixels, which is why it is a background task in the viewer and takes a
`Progress` with one phase, `query index`. The constellation query inside that
phase reports its counts to it and checks it for a cancel, which the search
returns as `SearchError::Cancelled`, as it does a cancel it finds in front of
the query or between the candidates.

`SearchOptions::min_inliers` is the bar, and it is the *only* place the bar is
written: it is what the report states a refusal against, and it is written into
the query's own params so an image the search would discard is never fitted.
`SearchOptions::constellation.min_inliers` is not read.

#### Placing a searched candidate

A warp is a fit to matched keypoints, and the pixel it gives can be a few texels
beside the place that shows the patch. The evaluation scores a candidate where
it stands, so one that far off can fail bars that the photograph meets. On a
track that holds a patch frame, `place_search_candidates` looks for the patch in
each added candidate's photograph and moves the candidate onto it. It is the
search the geometry search places its candidates by (§ "Searching by geometry"),
with the same references (the observation searched from, then the track's `in`
observations), the same reach (the track's `max_shift_px`), the same refusal of
a match on the edge of the search or past the reach, and the same rendering
through a measured surface.

**It has up to two starts, and the first find is taken.**

1. **The projection** of the patch's centre, where the warp's place is within
   the reach of it. The matches and the camera's pose then name one place, and
   the projection is the closer of the two wherever the pose is right.
2. **The warp's place**, where it is not within the reach, where the centre does
   not project into the photograph, and where the search from the projection
   finds nothing. The descriptor search is what finds a photograph whose pose is
   too wrong for the geometry search, and there the projection says nothing
   about where the patch is.

**A candidate found from neither keeps the warp's place** and is reported as
`NotFound`. It stays on the track because the descriptor matches are its
evidence, and the evaluation judges it as it judges any other. It does not take
the projection: a search from there that finds nothing within its reach is a
sign that the pose is wrong. A camera the patch faces away from is
not searched, since the patch rendered from behind is its own mirror image, nor
is one whose model cannot project the patch's centre, as with the centre behind
a pinhole camera; their candidates are `NotFound` too.

**No score is asked of a found place.** The geometry search has its two bars
because an image it proposes has no evidence but its score. A descriptor
candidate has its matches, and the evaluation that follows scores every
candidate against the track's thresholds, so a bar here would only remove rows
the panel shows beside the number they fail on.

**Nothing is placed**, and `placement` stays `None`, at the cluster stage, whose
refinement registers the seed itself, on a track with no patch frame, and on a
track that gives the search nothing to align to, as where fewer than two of its
observations hold the whole patch in frame. The candidates then stand at the
warp's places. A direction patch (`w = 0`) is placed as a finite one is.

**It is a call of its own, after the query,** because the query is what says
which photographs are needed. `search_placement_images` names them, the
references' and the candidates', so a caller that decodes photographs for the
step decodes those and not the capture's. A caller of the query alone, as the
cluster-stage cascades are, passes no reconstruction and no photographs. The
step reports `place candidates` to its `Progress` with a count, checks it for a
cancel before each candidate and inside each search, and returns no track when
cancelled.

**The report's sentence** adds how many candidates stand half a texel or more
from the warp's place and how far, in the geometry search's words, and then how
many were looked for and not found: `3 images matched, 3 candidates added, 2
moved up to 4.2 texels, 1 not found near the matched place`. A part that counts
none is left out.

### Searching by geometry

`search_geometry` is the track-stage counterpart to `search_descriptors`: it
asks which other cameras see the patch the track already carries, using the
same patch-view selection that `sfm embed-patches` runs per point. It projects
the finite patch or direction patch (`w = 0`) into every supplied camera,
requires the existing front-facing, cheirality and image-support gates, finds
the patch in each photograph that passes them, and
admits a view only when its rendered patch there clears the relative-ZNCC bar
against a trustworthy reference appearance. The bar is the editable track's own
`thresholds.geometry_search_min_relative_zncc`; changing the panel box therefore changes the
next geometry search by the same rule it changes a batch view selection.

**Each photograph is searched from the projection.** An image's pose can be a
few texels wrong, and the patch's projection is then beside the place that
shows the patch. The search asks view selection to place each candidate before
it scores it
([patch-view-selection.md § Placing a candidate before scoring it](../patch/patch-view-selection.md#placing-a-candidate-before-scoring-it)),
with the keypoint search that Add Image to Tracks places a new view by. It
looks as far as the track's own `max_shift_px`, the radius an evaluation looks
for a peak within, up to the 64 texels a placement searches, and aligns every
candidate to the track's reference observation, or to the reference-view
rule's pick where the basis does not hold it. Three outcomes follow:

- a candidate whose best match is **on the edge of the search**, or past the
  reach, is refused, since the true place may be outside, and
  `refused_at_edge` counts the images the track does not name;
- one found further than half the reach from its projection is a **long move**
  and has to clear `geometry_search_min_relative_zncc_long_move` as well;
- any other has the one bar to clear, at the place it was found.

A track that gives the search nothing to align to, as where fewer than two of
the basis hold the whole patch in frame, has each image scored at its
projection against the one bar and added there. Such an image counts as
neither moved nor refused at the edge.

**The row names the appearance being searched from.** Its observation is first
in the reference basis even when its verdict is `out`; the
track's other `in` observations follow in observation order. Duplicate images
are removed first-seen, so the selected row wins. Each basis render is anchored
at that observation's own `site()`, while an image the search considers has no
sighting yet and is scored at its place. This is
patch-view selection's anchored reference mode: the row gesture chooses real
source appearance without giving up the robust consensus of the observations
already accepted.

**An admitted image arrives as a seed and no decision.** Its pixel is the
place found, which is also its keypoint, as for any observation
added at the track stage. Its shape is the `u`/`v` half-frame projected at the
patch's centre,
converted from the negative-determinant patch-frame convention into the
positive-determinant cluster/SIFT convention and divided by the cluster radius,
exactly as a track-to-cluster stage change seeds an observation. The row is an
unpinned `out` with `Provenance::Sweep`, carries no measurement, and the next
evaluation turns it `in` when it clears the thresholds. An image the track already names is reported and
left byte-for-byte alone, including an `out` verdict or a pin; the source image
and all other reference images are excluded by the selector itself. Repeating
the same search is therefore idempotent.

**A measured track is searched through its surface.** Where the track
carries a measured patch surface and `edited` holds patch surfaces at the
selection's resolution, the search renders the track through the surface the
bench renders its tiles through (`RenderSurface`, § "The patch surface"),
which `GeometrySearchOptions::render_surface` returns: each image with the
visibility bits the track holds for it, and an image it holds none for,
such as one the track does not name, with the default row, every included
texel seen. Patch-view selection then builds the reference's
support through the surface, scores every view through it by the exact warp,
and culls with its heights
([patch-view-selection.md § Through a measured patch surface](../patch/patch-view-selection.md#through-a-measured-patch-surface),
which gives its measurements on the four ground truths). Any other track is
searched on the flat square, exactly as one in a value without patch
surfaces. The candidates are placed through the same surface they are
scored through.

**The report says what moved.** Its sentence gives the images matched and the
candidates added, then how many of the added were found half a texel or more
from the projection and how far, then how many images were refused at the edge:
`3 images matched, 2 candidates added, 1 moved 3.0 texels, 1 refused at the edge
of the search`, or `2 moved up to 4.2 texels` for several. A part that counts
none is left out. Under half a texel is the search's sub-texel step, which
nearly every candidate takes, so it is not counted as a move.

The operation accepts finite and infinity patches because patch-view selection
already searches, renders and projects both homogeneous forms. It refuses a
cluster-stage track, a track with no frame, a source observation with no site,
or a reference image beyond the supplied view table rather than inferring
geometry the track does not carry.

The work reports `build reference`, `score views`, and `add candidates` through
`Progress`. It polls before and after reference construction and between views
and additions; cancellation returns no grown track, so a caller never installs
a partial list. The order of the added rows and of the report is deterministic: newly
admitted views are in ascending image index, after the selector's reference
basis.

### Evaluating

`evaluate` fills the measurement slots of every observation at the stage the
track is in, whatever its verdict, and **moves nothing else**: the position, the
frame, the bitmap and every keypoint come back as they went in. An `out`
observation is scored the way an `in` one is, so a refusal is shown beside the
number it would have been judged on and a box can propose taking it back.

**Before it reads a photograph it checks the track's images.** An observation
naming an image `images` holds no view for is refused as
`EvaluateError::NoView`. At the track stage, observations whose photographs
differ in channel count, a grey one and a colour one, are refused as
`EvaluateError::ChannelCountsDiffer`, naming the track's first image and the
first that differs from it: a view's tile has its photograph's channel count,
and the track-stage kernels compare the tiles with each other and with one
bitmap. The cluster stage's kernel scores each member only on the channels its
photograph shares with the template, so it takes such photographs. Photographs
read from files are decoded to RGB, so only photographs built in memory can
differ. The track-stage fit (as `FitError::ChannelCountsDiffer`),
`render_bitmap_in_place`, `score_bitmap` and the normal steps make the same
check.

**Then the bars decide every unpinned verdict.** The readings are painted onto
the unpinned rows exactly as `apply_thresholds` paints them, in both directions,
best score first and one `in` per image, and `EvaluateReport::turned_in` and
`turned_out` say what moved. An unpinned verdict is therefore always what the
bars say about the latest reading: a row a search or a pixel gesture added joins
the track when its first reading clears every bar, a row a step moved past a bar
is turned out by the evaluation that follows, and one a fit moved back within
the bars is turned in again. A pinned verdict is never moved, which is why a
point's rows arrive pinned, with the one exception below. The bars judge the scores against the bitmap, so a
row with no score, on a track with no bitmap, is left where it is, unless the
reading found it off its photograph or its ray grazing the patch plane. A row
the reading found off its photograph (`OffSensor`) is the one exception to a
pin: the bars unpin it and turn it `out` even where it was pinned, since it names no place
a commit could write and its pin was a ruling on a place it has left. A row
whose ray grazes the patch plane (`Grazing`) is proposed `out` too, since its
view cannot read the patch, but keeps its pin: its keypoint still names a
place a commit can write, so the pin still rules on the sighting the person
judged;
`evaluate_rendering_bitmap` renders the bitmap first where it is missing or
moves to the rule's pick, and repaints after the scores against it are read.
Where that repaint moves the rule's pick to another row on a track whose
reference is not held, it renders the bitmap from the new pick and scores and
judges the rows again, so every verdict the bars set is judged against the
bitmap the track is returned with (§ "The stored bitmap's reference").

**An evaluation that only follows a repaint does not repaint again.** A
track-stage reading depends on the rows that are `in`: the reference-view rule
reads them, and the reference the localizer aligns to and a bitmap the rule
renders are the tile of one of them, so
a repaint that changes the `in` set leaves readings taken under the set before
it. The next reading can then say something different about other rows, and were
it to repaint too, a row turned `in` could drop another below a bar, that one's
turn could move the first back, and the table would flip without end. So the
evaluation whose repaint moved a verdict marks the track it returns
(`EditableTrack::repaint`), and an evaluation of a track that carries the mark
(`EditableTrack::repainted`) reads the rows under the new set and leaves every
verdict where it is, unless `evaluate_rendering_bitmap` moves its bitmap: a new
bitmap means new scores, which the bars judge. The mark records the rows the
bitmap has been rendered from since the step, so a chain of such evaluations
cannot move the bitmap back to one of them. The table settles after at most one extra reading; a row
that reading puts out of step with the bars shows as a verdict the bars
disagree with, and the next step's evaluation repaints it.

The mark has to say "nothing but the repaint has changed since the readings
were taken", and it does so by belonging to the one value the evaluation
returned. Every step makes its new track by cloning the old one, and cloning a
`RepaintMark` gives an empty one, so any step, whether it moves a patch, changes
a bar or sets a verdict, hands the next evaluation an unmarked track that is
repainted as usual. A caller that holds the returned track behind an `Arc`, as
the bench does, passes the marked value itself to the next evaluation. The mark
also records the verdicts and pins the repaint left and is honoured only while
the track still carries them, so a verdict changed in place rather than by a
step does not inherit it. `render_bitmap_in_place` carries the mark across,
because the bitmap is nothing a reading or a verdict depends on. Equality
ignores the mark. The two alternatives this rules out: comparing the whole track
with the one the evaluation returned fails on a `NaN` in a self-similarity
surface, and comparing only the `in` set cannot tell the repaint from a step
that kept the verdicts and moved a patch.

**At the cluster stage** every observation's seed is a member of an in-memory
`.matches` cluster, and
[`refine_cluster_patches`](../patch/cluster-patch-refinement.md) is run over it
through its borrowed-pyramid entry. The kernel picks the reference -- its
largest-scale usable member -- cuts the template there and warps every other
seed onto it; what lands in each observation's slot is the refined position and
shape, the achieved ZNCC, the drift from the seed, the observation's own tile
self-similarity radius and the kernel's `member_status`. The kernel runs at the
cluster's own radius rather than the one in the evaluation's options, so the
square it registers is the square the seeds were written against. The payload's
reference is set to where the kernel cut, and `ClusterPayload::template` to the
reference's own tile on the template grid, sampled by the kernel's own sampler.
No pose is read, so a cluster evaluates on a node whose images have none.

The self-similarity radius is read at each observation's **seed** geometry,
where the kernel cuts the tile it registers. The kernel's own member
gate is off (§ "The ZNCC self-similarity radius"), so a member's tile is judged
by the track's `max_zncc_self_similarity_radius` and never by a
`RejectedUnlocalizable` status.

The evaluation reports its phases through `progress` as `refine` and
`self-similarity` at the cluster stage, `localize`, `self-similarity` and
`reference view` and `scores` at the track stage; a detailed
`progress` times the localizer's tile renders inside `localize`, the
self-similarity tiles' renders inside `self-similarity`, the renders at the
pixels a fit refused to walk rows to (`walked_to`) inside their own
`walked tiles` phase between `self-similarity` and `reference view`, and member
coherence's renders inside `reference view`.

**At the track stage** the reading is **one round** of
[`localize_patch_keypoints`](../patch/patch-keypoint-localization.md) over the
observations *where they sit*: the cores are cut at the pixels the observations
already carry, the template is the render of the round's reference observation
at its own keypoint, each other observation is aligned to it, and the peak of
its shift search says where the correlation would rather be. The reference is
the one the track holds (`TrackPayload::reference`) where that row is in the
round, `in`, carries a keypoint and the bitmap is not waiting for the render
that hands the reference to the rule (`TrackPayload::bitmap_pending`);
otherwise the reference-view rule picks one from the renders at the round's
keypoints. A bitmap for judging names no reference, and the rule picks there
too. The reference's own row is not moved and reads a shift of `0`. The peak
is reported as a distance and never taken, so a reading is a reading. Each row's tile is then rendered at its keypoint and read against the
stored bitmap for its score. What lands in each slot is:

| Slot | What it says |
|------|--------------|
| `blur_matched_zncc` | The **score**: the row's tile at its keypoint against the stored bitmap, the bitmap alone blurred to the row's sharpness where it is sharper along every direction (the plain score where it is not); `1` on the bitmap's own row (§ "The reference view", "The scores against the stored bitmap"). What `min_zncc` paints on and the cell is coloured by. `None` where the track has no bitmap on the tile's grid. |
| `blur_matched_zncc_middle` | The same over the middle square of the tile only (§ "The middle ZNCC"). What `min_zncc_middle` paints on. |
| `blur_matched_zncc_grid` | The same over each ninth of the tile (§ "The ZNCC grid"). |
| `plain_zncc`, `plain_zncc_middle`, `plain_zncc_grid`, `bitmap_blur_sigma`, `sharper_than_bitmap` | The whole, middle and grid scores against the bitmap as stored, the blur's width (`0` where read plain), and whether the row is sharper than the bitmap. No bar judges them; they show what blur matching changed. |
| `seed_shift_px` | How far the localizer's correlation peak against the reference render, searched within the track's `max_shift_px` of where the sighting is, sits from the observation's own keypoint, in patch-grid px on the patch's plane, both ends through the unprojection the localizer seeds from; `0` on the reference's own row. The **sighting's** own evidence, and what `max_shift_px` paints on. In the unit of the self-similarity radius, so a shift inside the radius is within what the patch cannot tell apart. Present is also the statement that the localizer read the row: `None` where it could not, and the shift bar then does not judge the row. |
| `walked_px`, `walked_to`, `walked_plain_zncc*`, `walked_blur_matched_zncc*` | Where a fit's bound refused to walk the row, and the scores against the bitmap of the tile there, plain and blur-matched, whole, middle and grid (§ "The fit's walk is bounded by the person's bar"). Set and cleared by a fit; the scores are read again by every reading that scores the rows. |
| `clamped_at_reach` | Whether the last fit took the keypoint the step through the track's measured surface held at its reach (§ "The fit's walk is bounded by the person's bar"). Set and cleared by a fit. |
| `projection_offset_px` | How far the observation's keypoint sits from the point's projection. A statement about the **point**: a mis-triangulated track shows a column of large offsets beside a column of zero shifts. What `max_projection_error_px` paints on before the track is triangulated. |
| `reprojection_error`, `ray_angle_deg` | The same residual in px and in degrees, against the position the track carries and the pixel the observation sits at. The px is what `max_projection_error_px` paints on once the track is triangulated. |
| `zncc_self_similarity_radius` and its middle, grid, ellipses and surface | How far the observation's own tile, through the frame anchored at its keypoint, slides over itself and still matches itself (§ "The ZNCC self-similarity radius"). What `max_zncc_self_similarity_radius` paints on. |
| `viewing_angle_deg`, `tilt_direction_deg`, `coverage`, `clipped_share` | The angle the view sees the patch at at the keypoint and the direction its ray leans in the patch's plane, the share of the tile on the photograph, and the share of the photograph under the tile that is clipped (§ "The reference view"). No bar judges them. |
| `zoom` | The tile's `[least, most]` zoom, `[1/σ_major, 1/σ_minor]` of the Jacobian of its warp at its centre, grid px per photograph px. No bar judges it; a commit stores it with the row's other readings (§ "The commit"). |
| `pair_zncc`, `pair_zncc_grid`, `cell_deficit`, `reference_view` | For an `in` row: its agreement with the other `in` rows over the whole tile and each ninth, how far it falls below the track's typical agreement in its worst ninth, and what the reference-view rule decided about it (§ "The reference view"). `None` on an `out` row. No bar judges them. |
| `colour_residual` | The colour residual of the row's view, or why it has none. An evaluation clears it and does not read it; `read_colour_residuals` does (§ "The colour residuals"). No bar judges it, and a commit does not write it. |
| `reason` | The localizer's refusal where it could not read the row, whether or not the row has a score; otherwise why there is no score, and absent where there is one. |

The projection offset, the residual and the self-similarity rows are filled for
every observation that has a pixel at all,
scored or not: a row the correlation could not reach still has a distance from
the projection, and that distance is often the thing that explains the row.

**The two distances are two questions**, and one column could not carry both.
Anchoring the shift at the projection -- which is what the localizer's own
`offsets_px` and its `max_shift_px` gate do -- makes a sighting five px from a
mis-triangulated point look like a sighting that moved five px, and turns out
the very observation that would pull the point back. The distance to the
projection has a bar of its own, `max_projection_error_px`, so the two
questions are judged apart: a row that fails only the projection bar, beside
rows that fail it too, says the point is off, and one that fails the shift bar
says the sighting is.

**A row without a score names its refusal.** `Unmeasured` is that name, one
short sentence each: `NoSeed` (nothing says where it sits), `OffSensor` (it sits
off the photograph), `NoProjection` (the point misses this view), `Grazing` (its
ray grazes the patch plane, with the cosine), `SeedTooFar` (its seed sits
further from the projection than the reading will widen its window for, with the
offset and the bound), `NoReference` (its round had no reference render to
align it to: no other observation of the round could be read, or the reference
observation's own tile left its photograph or carried no texture), `Unscorable` (its tile could not be scored: it runs
off the photograph, or no channel of it carries texture), `NoBitmap` (the
localizer read it, but the track has no bitmap on the tile's grid to score it
against) and `BitmapPending` (the localizer read it, but the bitmap the track
holds waits for the next render to replace it, so no row is scored against
it). The first five are decided before any correlation, from the observation and the geometry, which is
what lets the row carry the reason instead of simply going missing from the
kernel's answer.

**The track stage reads on the reconstruction's own patch grid.** Its patch-grid
px are one `R`-th of the patch's side, `R` being
`EvaluateOptions::patch_resolution` of the reconstruction: the edge of its patch
bitmaps where it stores them (an `.sfmr` declares it as
`patch_bitmap_resolution`; a column the viewer rendered for display counts too,
as it does for the fit's bitmap), and the localizer's own `resolution`, 24 by
default, where it stores none. [`evaluate`](../../../crates/sfmtool-core/src/bench/evaluate.rs)
runs the track stage's localizer and self-similarity reading at that `R`, and
[`fit`](../../../crates/sfmtool-core/src/bench/fit.rs) runs its localizer and
sub-pixel kernel at it too, so the shift, the self-similarity radius and its
ellipse, the stored bitmap and the bars that judge them are all in the grid of the
patch the reconstruction holds, and a caller that states a patch's zoom per
grid px (Track View's *Zoom* column) uses the same `R`. The two option fields
named `resolution` apply only to a reconstruction with no patch bitmaps. The
cluster stage has no patch yet and keeps the refinement kernel's own grid.

**The search radius is the track's shift bar.** How far from a sighting the
reading looks for its peak and how far a peak may sit before the bar refuses it
are one question, so they are one number, `max_shift_px`, in patch-grid px:
moving the bar evaluates the track again at the new radius.

**The search window is widened to reach the furthest seed.** The kernel anchors
its window at the point's projection and clips the integer part of a seed beyond
`search` back onto that bound, so a window sized for the bar alone would
start a far-out sighting short of where it actually is and report the
correlation of a place the sighting is not. Each round therefore runs at
`max_shift_px` plus the furthest seed's own offset
([`keypoint_grid_offset`](../patch/patch-keypoint-localization.md) is that
offset). In return, an observation in a round that holds a far-out seed can
report a peak further than the bar from itself, which is the honest reading
of a window that had to be that wide.

**And the widening is bounded, because it is a memory bound.** Every view of a
round renders a tile `resolution + 4 · window` on a side, so the memory one
round costs is the widening **squared**, per view: a seed a couple of thousand
px from the projection asks for gigabytes of tile in each photograph of the
track. Two numbers keep that from being asked for.

- `max_seed_offset_px`, 64 patch-grid px, is how far a seed may sit from the
  projection and still be read. A seed past it is left out of the round carrying
  `SeedTooFar`, with its own offset and the bound in the sentence, and every
  other observation of the round is read as it always was. Sixty-four is a
  little under three tile-widths at the default `resolution` of 24 -- a sighting
  a couple of patches from the projection is still read -- and a view's tile at
  the bound is about a megabyte and a half rather than a gigabyte. Past it, the
  correlation at the projection would say nothing about the sighting and the
  correlation at the seed is a question about a different surface, so naming the
  row is the whole of the answer.
- `max_cache_bytes`, 256 MiB, is what one round's tiles may take **together**:
  the offset bound holds one observation and this holds the round, which a track
  with enough views at the bound would otherwise exceed. A round past it is
  refused with `EvaluateError::TooLarge`, naming both numbers, **before**
  anything is allocated.

The order matters. An allocation the global allocator cannot make aborts the
process where it stands, taking the window and everything unsaved in it, so
these are decisions made from the parameters -- `plan_rounds` sizes each view's
tile from its seed's offset, and the round's total is read off the same formula
the localizer allocates by -- rather than attempts made and recovered from. What
is left is the unforeseen size, and the localizer reserves its own tiles and
shift grids through `try_reserve_exact`
([`patch-keypoint-localization.md`](../patch/patch-keypoint-localization.md)),
so even that comes back as a refusal.

**A fit runs the same rounds as the reading it ends with**, the bound included:
an observation the reading will refuse to read is one the kernels do not move
either, so the two cannot come to disagree about which sightings were in play.
The fit's own localization is not widened -- it registers each view within
`localize.search` of where it sits -- so the budget bites where the widening is,
which is the reading.

**One localization holds one observation per image**, because it registers a
point's sighting in a view and two sightings in one view are two hypotheses
about that view. So the first round is the `in` observations plus every other
observation in an image none of them holds -- the shape `add_observation` runs
-- and an observation in an image that is already spoken for gets a round of its
own, with the `in` observations minus the one whose image it wants, which
asks the same question about the other hypothesis. Where the one left out is
the reference row, that round's reference is the rule's pick among the rest. A
row read in the first round keeps that round's numbers: a contested round
re-reads the `in` observations with one of them left out, and that answers a
question about the *other* hypothesis.

#### The colour residuals

`read_colour_residuals`
([bench/colour_residuals.rs](../../../crates/sfmtool-core/src/bench/colour_residuals.rs))
gives each row of a track-stage track its colour residual, what its view shows
less what the stored colour model predicts for it
([colour-residual.md](../reconstruction/colour-residual.md)), through
`ColourResidualReader::read`. It reads the track as a commit would write it: the
patch frame at its stored precision, the measured patch surface where the
track's tiles follow one (`RenderSurface`), each row at its own site, and the
view-direction term `committed_view_direction_term` gives. The point's level and
the medians are over the `in` rows, and an `out` row is compared with those. So
the residuals of a point just put on the bench are the ones `colour_residuals`
reads for the stored point.

It is a step of its own, and `evaluate`, a fit and the normal steps do not run
it: no bar and no other reading depends on a residual, so only a caller that
shows them pays for them. `evaluate` clears them, since they are of the track
before it. A reconstruction whose colour model has no calibrated image is not an
error here: every row then has `NoColourResidualReason::ImageNotCalibrated`. A
track with no patch frame gives `NoPatch` on every row, and an image past the
end of `images` `NoPhotograph`. It carries the repaint mark across, as
`score_bitmap` does.

### Fitting

`fit` is the step that moves the track, and it runs the same rounds. At the
**track stage** the patch is localized into every view by the two kernels the
embed pass chains --
[`localize_patch_keypoints`](../patch/patch-keypoint-localization.md) then
`refine_patch_keypoints` -- against the frame the track carries, bearing and
all, the refine pass rendering each view through the track's measured patch
surface where it carries one (§ "The patch surface"); the `in` results are re-triangulated, the frame is placed at what they
resolve to (§ "Finite points and bearings") and the patch bitmap is rendered
from them. The payload takes the coordinate, the frame, the bitmap and the
observation it is the render of, the colour at that bitmap's centre where
that texel carries colour (alpha above `0`; the colour it had otherwise) and the
triangulation's condition number, and the
`FitReport` carries the classification: which representation the rays earned,
which outcome of the test settled it, and the numbers behind that.

**Every view is aligned to the reference render.** Both kernels align each
sighting to the render of the track's reference observation at its own
keypoint, in one pass: the reference the track holds (`TrackPayload::reference`)
where its row is `in`, carries a keypoint and is not waiting for the render that
hands it to the rule, and otherwise the reference-view rule's pick from the
renders at the sightings' keypoints. The reference's own keypoint is not moved.
When the reference changes, by `set_reference` or by unpinning its row, the
next fit aligns the sightings to the new one; a score is not a reason to align
them again. A fit needs two `in` sightings, one to be aligned to the reference
of another.

**An observation the kernels did not place keeps its pixel.** Out of frame, or
in no round at all, its keypoint stays wherever it already sat -- the one it
arrived with, or the cluster stage's refined position for a track just upgraded
-- so the column still says where the sighting is and the re-triangulation still
has its ray. One the kernels placed further than `max_shift_px` from its seed
keeps its pixel too, and says so (§ "The fit's walk is bounded by the person's
bar").

Where the track holds a defined reference (§ "The stored bitmap's
reference"), the bitmap is that row's tile at the keypoint the fit settled,
and the reference stays. Otherwise the bitmap is `render_patch_bitmap`
([../patch/reference-view.md](../patch/reference-view.md) § "The stored
bitmap"), run over the `in` views at the keypoints the fit settled: the tile of
the `in` sighting the reference-view rule picks, rendered at its keypoint,
named in `TrackPayload::reference`, or no bitmap, the track coming back
unchanged, where the rule finds no eligible `in` sighting
([../patch/reference-view.md](../patch/reference-view.md) § "The stored
bitmap"). It moves nothing.
Its grid is the reconstruction's own bitmap grid where it stores one, so what
is rendered is a tile the column can hold and a commit can write. The
evaluation the fit ends with reads its pick from the same readings, so where
the rule set the reference the row Track View marks as the reference is the
row the bitmap is the tile of; where the fit rendered from a defined
reference, the two can differ.

**A fit ends by evaluating its result**, and that reading is where every
per-observation number and every count in the `FitReport` comes from. `placed`
is the fit's own: how many observations the kernels moved. At the **cluster
stage** a fit *is* the refinement, which is what a reading is too -- a cluster
has no geometry behind it to move -- so the two steps run the one kernel and
report the same thing.

**A fit can be given a range.** The track-stage body `fit` and the cluster
upgrade share (`fit_track`) takes a `range: Option<PointDistance>`. Both of
them pass `None`, and the fit runs as above. With an entry, which only
[`refit_points`](refit-points.md) passes, for a point the value ranges, the
step that turns the fitted keypoints into a coordinate runs the triangulation's
distance rule
([../reconstruction/triangulation-rules.md](../reconstruction/triangulation-rules.md)
§ "A direction read at a held distance") in place of the classification, and
`FitReport::classification` is `None`. The keypoints are still triangulated
free first, so a ranged track is refused for too few rays exactly as a free one
is, and the report keeps that solve's condition number.

A fit writes the patch frame it finds whether or not the observations can be
measured against it, so observations that disagree with the camera poses come
back unmeasured at a moved point. A fit that refuses and reports instead is
proposed in
[`bench-inconsistent-fit-amendment.md`](../../drafts/bench-inconsistent-fit-amendment.md).

### Estimating the normal

A fit moves the patch along the sightings' rays and keeps the way it faces. Two
steps do the opposite: each estimates which way the surface under the patch
faces, turns the patch to that normal with `tilt_patch` (§ "Placing, sizing and
turning by hand"), and ends as a fit does, by reading the track back, rendering
its stored bitmap over the turned square and scoring every row against it. The
centre does not move, the turn is the least rotation, and it stops where
`tilt_patch`'s cap stops it, which the `NormalReport`'s `tilt` says. Both take
the track stage only, refuse a track at infinity (whose patch faces along its
own bearing) and need two `in` observations; `normal_preconditions` is that
half of their validation. Each also refuses an observation naming an image
`images` holds no view for, as `NormalError::Evaluate(EvaluateError::NoView {
image })`, before it reads any view.

**Only the masked-plane normal states a patch surface.** In a reconstruction
that holds patch surfaces, the grown-plane normal measures none, and the
heights a measured surface holds are stated against the plane the step
replaces. So wherever it answers, it gives the track it returns the unmeasured
surface of the frame it turned the patch to, the flat square of that frame with
the default rows, before it reads the track back: the bitmap and the readings
are the flat square's, and `NormalReport::surface_discarded` says that a
measured surface was discarded, which the step's sentence ends with ("measured
patch surface discarded, the patch is its flat square"). This holds where the
step leaves the normal as it was, as the grown plane normal does when no view
joined or the turn is large on weak evidence, since the step still answered
which way the patch faces. A track that carries an unmeasured surface, or none,
keeps it as it was. A refused step returns no track, so the track keeps its
surface with everything else. The masked-plane normal states the surface it
measured, and its Grown Plane stage keeps the surface the track carries,
which the masked plane then replaces (§ "The patch surface").

**`grown_plane_normal` fits one plane shared by every view to the
photographs.** [grown-plane-normal.md](grown-plane-normal.md) specifies it,
with its options, its report, its theory and the measurements behind its
defaults. It is Track View's *Grown Plane Normal* and the wire's
`fit_bench_track_normal` with the op `grown_plane_normal`, both at its default
options where the call gives no params, and it has a Python binding (`sfmtool.bench.grown_plane_normal`).
`bench::refine_normals` runs it, followed by the commit's record, on every
finite point of a reconstruction when its options choose it
([refine-normals.md](refine-normals.md)), the viewer's *Refine All Normals ▸
Grown Plane*.
It takes the fit's reference and a working grid of about one sample per
photograph pixel of the reference view, picks a few of the other `in` views by their
geometry, and for each view picked fits the plane's tilt and the view's image
shift so that the view's samples through the plane agree with the
reference's by ZNCC, over a window that grows from the grid's centre to the
whole grid. It trusts the keypoints it is given: every view is grown, and
every shift-only fit made, from the shift the view's keypoint implies, with
no search for another, so a view whose keypoint is off by more than its
growth recovers is left out, and a view with no keypoint is left out as
`NoKeypoint` without a growth. Fitting the keypoints is a separate step a
caller runs, such as `fit`: first where they may be off, and after the step
to relocalize them against the turned patch. It combines the views' own planes by a robust
information-weighted mean, with no fit of the views together, adds the
planes of the widest pairs of kept views matched against each other, and
when it turns the patch fits the shift alone of every view it did not
pick. It turns
the patch whenever one view joined, however low the plane's precision, unless
the turn is a large one on weak evidence (by default at least 70° and under
3 times the plane's weakest `σ`), when it keeps the starting normal and the
keypoints and reports the plane it found; and it reports the precision in
`NormalEstimate::GrownPlane`. Like every normal step it turns the patch about
its centre with `tilt_patch` and writes no keypoint: the image shifts it
solves for are the tilt fit's own unknowns, reported per view, and every
keypoint stays where it was given.

**`masked_plane_normal` fits the plane to the cells of a wider square that lie
on it.** [masked-plane-normal.md](masked-plane-normal.md) specifies it, with
its options, its report and its theory. It runs `grown_plane_normal` first,
then renders every chosen `in` view on that plane over a square three patch
widths across, measures each small cell's shift in each view against a
reference view, fits one height per cell across the views, and fits the
plane's tilt to the **member** cells (those whose height fits every view and
is near zero) connected to the centre, in damped rounds until the tilt left is
small. It reports `NormalEstimate::MaskedPlane`, with the Grown Plane stage's
report, the masked fit's outcome and the per-cell state a later call on the
same patch can start from. It reads each view at its keypoint, on the slid
patch that view sees, as `grown_plane_normal` does, and writes no keypoint.
In a reconstruction that
holds patch surfaces it also measures the patch's surface, turns the patch to
the surface's plane at its centre where that plane's slope is significant, and
puts the surface on the track it returns, which a commit then writes (§ "The
patch surface"); `MaskedPlaneFit::surface` says what it measured. In one that
holds none it measures none. It has a Python binding
(`sfmtool.bench.masked_plane_normal`); it is Track View's *Masked Plane
Normal* and the wire's `fit_bench_track_normal` with the op
`masked_plane_normal`, both at its default options where the call gives no
params; and `bench::refine_normals` runs it on every
finite point as its default step
([refine-normals.md](refine-normals.md) § "Choosing the step").

### Moving between the stages

`set_stage` is one operation in both directions. Setting the stage a track is
already at gives it back unchanged with `changed` false, so a caller can wire a
toggle straight to it and push no version for a step that did not happen.

**Up, cluster to track**, is the spawn pipeline's own steps over one candidate:

1. **Triangulate and classify** the `in` observations' refined cluster
   positions through their cameras, on the test of § "Finite points and
   bearings": the rays answer with a place or a bearing.
2. **Frame** the patch at that coordinate: the in-plane axes and half-extents
   are what the reference observation's affine shape, scaled by the cluster's
   radius, unprojects to on the plane at the triangulated depth
   ([`OrientedPatch::from_affine_shape_at_depth`](../patch/patch-cloud.md)), and
   the normal is the mean viewing direction, which is how `to_embedded_patches`
   frames a patch from the views that see it. For a bearing the same
   unprojection runs at unit distance and the frame becomes the tangent one, per
   that section. The reference is the cluster's
   own when it is `in`, and otherwise the largest-scale `in` observation, which
   is what the cluster kernel would have picked among them.
3. **Localize, refine, re-triangulate, render the bitmap and read back**, which is the
   track-stage fit above over seeds that are the cluster's refined positions.

The cluster-stage measurements are dropped with the stage: each describes a
registration against a reference and a template the track no longer has, and
the track stage measures every observation afresh against the patch.

**Down, track to cluster**, is always possible and lossy on purpose. Each
observation is re-seeded at its keypoint with the affine shape the format
derives by projecting the frame at that observation's anchor
([`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md)
§ "Deriving keypoint shape, scale, and orientation", the inverse of the framing
the upgrade does, so the two directions state one relationship), divided by the
new cluster's radius because that rule's columns are pixel half-axes and a
cluster seed is per keypoint-frame unit, and **read in the other chirality**.

That last is a convention, and it is the whole of the difference between the two
stages' shapes. A patch-frame shape has the projections of `u` and `v` as its
columns, and `v` points image-*up* while pixel rows count *down*, so a patch
facing the camera projects to a **negative** determinant. A keypoint-frame shape
is the `.sift` convention, a scaled rotation of **positive** determinant, which
is what a descriptor search seeds and what the cluster stage rasters its
template with. The two are one negation of the `v` column, applied on the way
down here and on the way up by `OrientedPatch::from_affine_shape_at_depth`,
which negates the second column of a positive-determinant shape so the patch it
builds faces the camera. A seed taken straight from the projection is the patch
*mirrored*, and no size tells the two apart: `det.abs().sqrt()`, which is how
both stages measure how big a patch is in a view, is the same number either way
round.

The reference
becomes the `in` observation with the largest projected patch scale, which is
the one showing the most of the patch -- and, where the track has no `in`
observation left, the largest of whatever it does carry, because a reference is
a seed to cut a template around and not a judgement about the sighting (§ "The
split"). The position, the frame and the
bitmap are dropped, and the track-stage measurements with them, since each was
made against that position and frame. This is the
step for a track whose observations were right and whose 3D hypothesis was the
problem: the cluster kernel then judges the observations on appearance alone,
and an upgrade builds the 3D afresh from whatever survives.

A track therefore carries the measurements of its current stage and no other.
What crosses a transition is what the next stage starts from: the refined
cluster positions become the seeds of the triangulation going up, and the
localized keypoints become the cluster seeds going down, which is the point of
taking a track down -- the sightings are what is being kept, and the 3D
hypothesis is what goes.

### The patch surface

In a reconstruction that holds patch surfaces
([../reconstruction/patch-surface.md](../reconstruction/patch-surface.md)), a
track-stage track can carry one (`TrackPayload::patch_surface`, a
`TrackPatchSurface`): a height field and a status, and visibility bits per
image, **stated against the patch frame they were read or measured in**,
which it keeps beside them as the reconstruction stores a frame
(`StoredPatchFrame`). Two steps put one there. `track_of_point` reads the
point's rows and status, and the bits of the first observation of each image,
stated against its stored frame; `masked_plane_normal` puts the surface it
measures there, measured, or unmeasured where it measured none, in the frame
it turned the patch to ([masked-plane-normal.md](masked-plane-normal.md)
§ "The measured patch surface"); and `grown_plane_normal`, where it answers,
puts there the unmeasured surface of the frame it turned the patch to, in
place of a measured one (§ "Estimating the normal"). A track built any other way (a cluster
upgraded, Track at Pixel, a split's second half) carries none, and a track
over a reconstruction that holds none carries none.

**No step that only moves the patch touches the rows.** A tilt, a spin, a
resize, a slide, a drag and a fit change the patch frame and leave the rows
stated against the frame they were stated against; a duplicate carries them
with everything else. A normal step does more than move the patch: it
answers which way the surface faces, so it states the rows itself, as above. They are read in the track's
frame as it stands (`TrackPayload::patch_surface_in_frame`, through
`TrackPatchSurface::in_frame`) by the rule every edit of a reconstruction
follows, `carry_patch_surface_rows` and `carry_visibility_row`
([../reconstruction/patch-surface.md § The rule](../reconstruction/patch-surface.md#the-rule)):
an unmeasured surface stays unmeasured; a measured one is kept where the frame
is the one it was stated in or moved by less than a twentieth of a texel,
read again from the new frame where it moved further, and unmeasured where
that leaves less than half of it or no centre texel. Reading from the frame
they were measured in, rather than carrying the rows at each step, resamples
a surface once however many steps moved the patch, and a patch moved back
where it was finds its rows unchanged.

**The bits follow the images.** A bit says what that image's photograph shows
of the surface, whichever sighting in it is `in`, so the bits are kept per
image. A point that observes one image twice, which the format allows and
`track_of_point` puts on the bench with both sightings `in`, is read with the
first observation's bits and committed with them for both. An
observation turned `out` is not written and its bits are not read; one turned
`in` again reads them again. An image the surface holds no bits for, such as
one a step added after the surface was measured, takes the default row, `1` at
every included texel, as an observation an edit adds to a reconstruction's
point does. Deleting an image drops its bits and renumbers the later images'
(§ "When an image is deleted").

A patch file stores visibility per observation rather than per image. A track
read from a patch file carries those rows as `PatchFileRows` with
`apply_on_commit` set, so its save and its commit write each observation's own
row, and a point that observes one image twice keeps both rows. A track read
from a point carries the rows for a save only, with `apply_on_commit` clear,
so an ordinary bench commit keeps the per-image rule above. The rows are
stated against the frame they were read in, and are used only while the track
still stands in that frame.

**The evaluation renders and reads through a measured surface.** Where the
track's surface, read in the frame its tiles are rendered in, is measured,
and the reconstruction holds patch surfaces at the resolution the tiles are
rendered at, each tile a row is read on is that row's view of the surface
(`render_observation_tile`, through `WarpMap::from_patch_surface`): the
photograph where each texel's place on the surface projects, with no image
data at an excluded texel or at one the image's bits mark unseen. So are the
tiles `score_bitmap` scores and the tiles at the pixels a fit refused to walk
rows to. A render of the bitmap (a fit's, `render_bitmap_in_place`,
`evaluate_rendering_bitmap`'s, a bitmap for judging) is its row's tile
through the surface, with alpha `0` where the tile carries no image data;
where the render is given no row and runs the reference-view rule itself, the
rule chooses among the rows' tiles through the surface and the chosen row's
tile is the bitmap, as `render_patch_cloud_bitmaps` renders a point stored
with no reference. The readings each row carries (the self-similarity
ellipses, the viewing angle, tilt direction and zoom, the coverage and
clipped share, the cell readings of the reference-view rule, and the scores
against the bitmap, which the bars judge) are read on those tiles, and each
row's pair ZNCC on member coherence's renders through the same surface
([../patch/member-coherence-validation.md § Members are rendered through a measured patch surface](../patch/member-coherence-validation.md#members-are-rendered-through-a-measured-patch-surface)),
so the evaluation's own pick, the row an evaluation that renders the bitmap
renders it from, ranks the rows by their renders through the surface, and is
the pick a render of the bitmap given no row makes from the same keypoints.
So the
bitmap and the readings a commit writes for a measured point are those of
its surface's render, as
[../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) § "A
measured point" defines them, and they are what `--refine-normals`, Refine
All Normals and `refit_points` store for the same point and frame after
rendering it again: the bitmap and the colour byte for byte, and the
readings to within float rounding, since the bench reads the whole tile's
ellipse from the sums of its nine cells and those writers from the whole
tile's sums. A fit reads the
surface in the frame it places the patch in, before the payload holds that
frame. `RenderSurface` in
[`patch_surface.rs`](../../../crates/sfmtool-core/src/bench/patch_surface.rs)
decides which surface the tiles follow, and SfM Explorer's Track View draws
each row's tile through the same one
([../../gui/track-view.md](../../gui/track-view.md) § "The patch surface").
A fit's refine pass, and so each point
of `refit_points`, renders every view through the surface too
([../patch/keypoint-subpixel-refinement.md](../patch/keypoint-subpixel-refinement.md)
§ "Through a measured patch surface"), so the keypoints a fit settles are
fitted to the surface's renders. The localizer before it searches the
integer grid on the flat square: that search only has to land each sighting
within the refiner's reach, and its widened context tile, read at every
shift as a window of one render, cannot slide a surface, whose texels move
at their own heights. Its sub-pixel step, in a fit's localize pass and in
the evaluation's reading of each row's `seed_shift_px`, reads the surface
([../patch/patch-keypoint-localization.md](../patch/patch-keypoint-localization.md)
§ "Through a measured patch surface"). The normal steps' own reads stay on the flat square
too: they place and turn the patch, and the masked-plane normal measures the
surface from them. A track whose surface is
unmeasured in that frame, one that carries none, and one over a
reconstruction that holds no patch surface, or holds it at another
resolution, are read and rendered through the flat square, exactly as a
track with no surface is. Where a bitmap's centre texel carries no colour, as
where the reference does not see the surface there, the track keeps its
colour and the commit writes it.

The commit writes the surface in the frame it writes (§ "The commit"). A
track carrying no surface states none, and the commit leaves the point's
surface to the reconstruction: the point it replaces has its rows carried into
the new frame by the same rule, and a new point is unmeasured. A commit into a
reconstruction that holds no patch surface, or one at another resolution,
states none, so a commit never gives a reconstruction patch surfaces it did not
hold.

### The commit

`commit` is the only step that touches the reconstruction, and it is one
ordinary point edit. It builds a `PointRecord` from the track-stage payload and
the `in` observations: the coordinate the track carries with the frame's own `w`
(§ "Finite points and bearings"), the frame it stands on,
the patch bitmap, the colour read from that bitmap's centre (the track's own
colour where the centre texel's alpha is `0`), the normal the
frame states, the root mean square of what the last evaluation measured as each `in`
sighting's reprojection error in the point's `rms_reprojection_error` (zero where nothing
was measured, which is what a point no observation could be scored for carries
anywhere else), and one observation per `in` sighting with its keypoint and, in
`observation_confidence` where the column exists, its blur-matched score against the
bitmap (`blur_matched_zncc`) clamped to `0 ..= 1` and scaled to a byte, a measured score
that would round to `0` raised to `1`: `255` for the reference observation,
`0` where the row has no score or the score is not a number. Each observation
also carries its **readings** (`measurement_reading`), the row
[../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) §
"Observation readings" stores: the self-similarity ellipse its last evaluation
read on its tile in grid px, the viewing angle, tilt direction and zoom of that
tile, and its plain and blur-matched scores against the bitmap, the scores
`NaN` where the commit writes no bitmap (a file without them, or a bitmap for
judging) since they would name a bitmap the file does not hold. A commit into a
reconstruction with no readings brings the columns, under the options the
rows were read with, every other observation's row not measured. Each row
stands under the options its tile was rendered and read with
(`TrackMeasurement::reading_options`: the evaluation's resolution, its
localizer's sampler, member coherence's window and the self-similarity
reading's settings); a row whose options are not the reconstruction's, as
where its readings were taken at another resolution, is written with nothing
measured. The
observations are written in image order, which is the order a stored track is in
and every reader of one relies on. Where the reconstruction carries reference
observations (it does wherever it carries patch frames), the record's
`reference_observation` is the place in that order of the sighting
`TrackPayload::reference` names, with or without a bitmap, `-1` where it
names none or names a sighting that is not `in`. Where the reconstruction
holds patch surfaces at the resolution of the track's surface, the record
states that surface carried into the record's frame: its height row and
status, and each observation's bits (§ "The patch surface").

The validation and the record are `point_record` in
[`commit.rs`](../../../crates/sfmtool-core/src/bench/commit.rs), crate-visible,
which `commit` calls before its edit and [`refit_points`](refit-points.md) calls
for every point it fits, so the two write one record for one track. Its record
is always free; the refit replaces the constraint with the point's own. The
refit writes the record into the base's columns rather than through the
overlay, and brings a readings column into a reconstruction that has none as a
commit does ([refit-points.md](refit-points.md) § "Writing the answers").

**The committed point's view-direction term** is the replaced point's, carried
into the frame the record states by the rule every edit follows
([../reconstruction/colour-model.md](../reconstruction/colour-model.md#the-view-direction-terms)):
none where the patch changed size, where the track absorbs another point, since a
merge is no one point's patch, or where the point is new.
`committed_view_direction_term` gives it for a track that is still being edited,
with no commit made and whether or not one would be refused, from the same
origin, absorbed points and frame `commit` uses. Track View's picture of the term
is drawn from it.

- **With no origin that resolves**, `EditedReconstruction::add_point`.
  `replaced` is `None` and the map is a `Created` naming the index it took.
- **With an origin that resolves** in the value being committed into,
  `replace_point` on that index. `replaced` names it and the map is a
  `Replaced` of the one pair.
- **With `in` observations whose provenance names a point** other than the
  origin, those points are deleted as well, because a track cannot observe an
  image twice and a reconstruction should not hold two points for one surface.
  Only `in` observations count: an `out` sighting pulled from a
  point leaves that point alone. This is the merge, and the map becomes a
  `Chain` of the write and a `Removed` of what it absorbed, which is what
  `absorbed()` reads back.

The children of the patches the write replaces or absorbs become children of
the written point's patch, whose parent is the replaced point's where that is
no absorbed point and not inside one
([../reconstruction/patch-parents.md](../reconstruction/patch-parents.md)). With
no origin that resolves, the written patch has no parent.

An origin whose point the value no longer holds names nothing, and the commit
creates rather than refusing: the person is looking at a track whose point was
deleted under it.

**A commit that would change nothing writes nothing.** Where the origin
resolves, already holds exactly the record the commit would write, and nothing
is left to absorb, the value comes back as it stands with `changed: false`,
`point` naming the point that already holds the track, `replaced` `None` and the
map an empty `Chain`; every other commit reports `changed: true`. Otherwise
committing one track twice deletes a point and re-adds an identical one at a new
index for each press, and a value's history fills with versions that say
nothing. The comparison is `PointRecord::agrees_with`, which is exact on the
stored representation -- the `f64` coordinate as stored, the `f32` keypoints, the
`u8` confidences, the whole bitmap -- because what it answers is whether writing
the record would leave the point as it is, and a position that moved by a stored
amount is a point that moved. Its one concession is that two `NaN`s in a column
agree, a free point's constraint distance being `NaN` by definition. The
observations are compared in the order they are stored, which the commit sorts
into, so a bench holding the same sightings in another order is the same track.

Four things are therefore changes even where the record is the one the point
holds: a track with **no origin** (it creates, which a second copy of one
landmark is meant to do -- nothing here looks for an identical point elsewhere in
the value), an origin whose point has **gone** since, and a track with a sighting
still to **absorb** from a live point, and an origin whose reference observation
only the display render picked (**display-only**): a commit saves the reference
the bench holds, so it writes that point again with the mark cleared, and a save
then writes the reference rather than `-1`.

Two columns the commit writes are not carried across from the point, so the
*first* commit of a point put on the bench and left alone is in general a change:
the colour, which is read from the patch bitmap's centre, where that texel
carries colour, rather than from the stored byte, and the `rms_reprojection_error`, which is the root mean square of what the last evaluation
measured and is zero for a track nothing has read. Everything else round-trips
exactly, and after that first write the two agree.

**The commit does not triangulate.** A track commits with the position it
carries, so the record that is written is one the numbers on screen describe,
and a track that carries no position refuses naming the fit as the step
that is missing. After a commit the track is unchanged; `EditableTrack::with_origin`
is what a caller re-seats it with so a second commit replaces what the first
wrote.

The refusals are: the cluster stage (*"upgrade it before committing"*), a
`sift_files` reconstruction (an observation the localizer placed is a keypoint
and not a feature index), fewer than two `in` observations, no position, no
frame or no bitmap where the reconstruction stores one per point, an `in`
observation with no keypoint, and an image past the image set.

`CommitReport::label(node)` writes the sentence a log records, which needs the
name the caller knows the reconstruction by: `Committed track: 5 observations in
bull, replacing point 1207, absorbing 2 points`, or, for the commit that wrote
nothing, `Committed track: no effect, point 1207 of bull already holds it`.

### When an image is deleted

An observation names its photograph by its index in the reconstruction's image
set, and deleting an image from the reconstruction moves every later image
down by one. A track carried across that delete unchanged would name, in every
observation past the deleted image, the photograph after the one it was sighted
in, and a commit would write those pixels into the wrong images.
`EditableTrack::delete_image(image)` is the track as it reads after the delete:

- the observations in `image` are dropped, with everything measured about them;
- an observation in a later image has its index lowered by one, and keeps its
  place, verdict, pin and measurements, since the photograph and its pose are
  the same ones;
- a cluster's reference follows its observation. When the reference itself was
  in `image`, it is pointed at the first observation left and the template is
  dropped, as a split does, because the template is a cut around the old
  reference;
- a track-stage track's `TrackPayload::reference` follows its observation the
  same way. When the observation the bitmap is the render of was in `image`,
  the bitmap is dropped with the reference (§ "The stored bitmap's
  reference");
- the patch surface a track-stage track carries drops the bits of `image` and
  lowers the image of every later image's bits by one;
- the origin is left alone. It names a point by version and index, and the
  caller follows it through the delete's own point map like any other.

It returns where each observation went, entry `i` being the new index of
observation `i` or `None` for one that was dropped, so a caller holding indexes
into the list (the viewer's selected rows) can follow them. It returns `None`
for a track that observes no image at or past the deleted one, which nothing
about it changes. What happens to a track left with no observations is the
bench's decision ([bench.md](bench.md) § "Deleting an image"), not the track's.

The position and the patch a track-stage track carries are not refitted: the
deleted image takes nothing away from where the point is, only one of the rays
it was fitted to. The next evaluation reads the remaining observations against
them, and a fit re-triangulates from what is left.

### When the images are put in another order

Sorting the reconstruction's images by name gives each image another index and
drops none. `EditableTrack::renumber_images(new_indexes)`, `new_indexes[i]`
being the index image `i` takes, is the track as it reads after it: each
observation's image is renumbered and the observation keeps its place in the
list, its verdict, pin and measurements, so a cluster's reference, a
track-stage reference and the patch file's rows, which name observations by
their place, are left as they are; and the patch surface a track-stage track
carries moves each image's bits to its new index, kept in ascending order. It
returns `None` when no image the track names takes a new index. Nothing is
refitted, since no photograph or pose changed.

## Parameters

`geometry_search_min_relative_zncc` defaults to view selection's own bar, read from its
parameter type rather than written out again, so the bench and the batch pass
start from the same bar and moving it is the person choosing to differ. The
other eight are the bench's own. `geometry_search_min_relative_zncc_long_move`
is `BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE`: the search takes the
best match within its reach, and one far from the projection is more likely
another piece of surface that looks alike, so it has to match better, while a
short move keeps the lower bar. `max_shift_px` is
`BENCH_MAX_SHIFT_PX`, the localizer's own search radius, because on the bench
it is also the radius a reading searches and the bound on a fit's walk
(§ "The fit's walk is bounded by the person's bar"). The two stages judge
different scores and have their own ZNCC bars (`Thresholds::zncc_bars`).
`min_zncc` and `min_zncc_middle` are the track stage's, `BENCH_MIN_ZNCC`
(`0.70`) and `BENCH_MIN_ZNCC_MIDDLE` (`0.50`), on the blur-matched score, measured as below; a tile
read against one view's render reads lower on a correct sighting than the
cluster refinement's score after it has fitted a whole affine warp, and the
batch pass keeps its `0.85`. `cluster_min_zncc` and `cluster_min_zncc_middle`
are the cluster stage's, `BENCH_CLUSTER_MIN_ZNCC` and
`BENCH_CLUSTER_MIN_ZNCC_MIDDLE`, both `0.7`, below the refinement's `0.85`,
which turned out sightings a person would keep; they are not measured.
`max_zncc_self_similarity_radius` is
`BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS`, the keypoint localizer's default
member bar, which the bench applies in its painting rather than in the kernel
(§ "The ZNCC self-similarity radius"). `max_projection_error_px` is
`BENCH_MAX_PROJECTION_ERROR_PX`, 40 source-image px, permissive on purpose:
the bench is where a person finds the observations that do not quite fit the
point, and bundle adjustment then pulls the point and the cameras together. A
track keeps the bars it
was made with: one created under an earlier default carries that default until
someone moves it.

**How the track stage's ZNCC bars are measured.** The measurement samples 150
tracks of at least four observations from each of eight reconstructions: the
seoul_bull and kerry_park ground truths, whose members are correct, and six
solves (kerry480, a badlands panorama, a mossy railing, a gallery sculpture,
the dino toy and a Christmas tree), whose members are assumed correct. Every
view is aligned to the reference render (§ "Fitting"). 1,169 of the 1,200
tracks have a reference row and receive planted views. A wrong view is a
substitution: a square of another place in the same photograph, either the
most similar one found or a random other point's keypoint, is pasted unwarped
over the row's keypoint in an image the track observes, or over the point's
projection in an image it does not. The square's half-width is the
footprint's radius plus 10 px, so it covers the footprint with a margin; the
footprint's radius is 20 source px at the median, from 8 at the 10th
percentile to 49 at the 90th. A substitution's similarity is the ZNCC of the
pasted content with the true content over the footprint. True members blurred
with a Gaussian of sigma 1.5 or 3 source px, the same width whatever the
footprint, count as members to keep: a blurred view of the right place is a
view to keep, and the bars are not there to catch focus. Planted rows are
pinned `out`, so they do not change the other rows' readings. Every row is
read on both scores against the stored bitmap, plain and blur-matched, and
the bars are evaluated on each. The bitmap is blurred for 10.4% of the
members, 68.6% of the blurred members and 55.5% of the similar substitutions.

**Most planted views fail a geometry bar.** 78% of the judged substitutions
fail some geometry bar (75% of those in observed images), against 12.9% of
the members. The projection bar turns out at most 1.5% of them. The shift bar
turns out 50% to 75% of them, by kind and image, against 2.0% of the members,
and the self-similarity bar 47% to 64% of the similar ones, against 10.7% of
the members. Part of this is likely the planting: the pasted square's edge
lies inside the tile. A row that fails a geometry bar is out whatever the ZNCC
bars are, so the measure of the ZNCC bars counts only the rows, members and
substitutions, that clear every geometry bar. Substitutions in images the
track does not observe are left out of it too: there the unmodified true
pixels at the projection fail a blur-matched `0.70` bar in 63.4% of the cases
that clear the geometry bars (occlusion, the viewing angle), so turning out a
substitution there says little about the bar. They are reported apart.

The objective is the mean over tracks of the average of two shares, over the
rows that clear every geometry bar: the members kept (blurred ones included)
and the substitutions in observed images turned out. The grid is the whole bar
from 0.50 to 0.85 in steps of 0.05, with the middle bar off or from 0.30 up to
the whole bar, on each score. The pick is held out by reconstruction: the
grid's best on seven reconstructions is scored on the eighth.

Of the judged rows that clear every geometry bar, the ZNCC bars turn out
(substitutions) or lose (true rows), with `n` the rows each share is over and
the middle bar off unless a column names it:

| Rows that clear every geometry bar | n | plain `0.65`, the default before | plain `0.70` | blur-matched `0.65` | blur-matched `0.70` | blur-matched `0.70` / `0.50`, the default |
|---|---|---|---|---|---|---|
| Substitutions in observed images, similarity below 0.5 | 423 | 96.0% | 98.6% | 95.5% | 98.1% | 98.3% |
| … similarity 0.5 to 0.7 | 95 | 78.9% | 86.3% | 75.8% | 85.3% | 85.3% |
| … similarity 0.7 to 0.85 | 22 | 45.5% | 63.6% | 31.8% | 59.1% | 59.1% |
| … similarity 0.85 and above | 6 | 33.3% | 33.3% | 33.3% | 33.3% | 50.0% |
| … all, turned out | 546 | 90.3% | 94.3% | 88.8% | 93.6% | 94.0% |
| Substitutions in observed and unobserved images (all plants), turned out | 841 | 92.5% | 95.7% | 91.0% | 95.0% | 95.2% |
| Members, lost | 7,126 | 3.1% | 5.9% | 2.7% | 5.2% | 5.8% |
| … members whose bitmap is blurred, lost | 695 | 6.5% | 12.9% | 2.6% | 5.6% | 6.6% |
| Blurred members, lost | 922 | 5.2% | 9.0% | 1.0% | 1.8% | 2.1% |
| True pixels at the projection in unobserved images, lost | 418 | 58.9% | 64.8% | 57.4% | 63.4% | 63.4% |

Per-track means of members kept / substitutions turned out, on the
objective's rows, and beside them with every bar applied to every member and
every substitution in every image (all plants):

| Reconstruction | plain `0.65` | plain `0.70` | blur-matched `0.65` | blur-matched `0.70` | blur-matched `0.70` / `0.50` | All plants, every bar: plain `0.65` | All plants, every bar: blur-matched `0.70` / `0.50` |
|---|---|---|---|---|---|---|---|
| seoul_bull ground truth | 91.3 / 96.9 | 85.9 / 99.0 | 92.5 / 94.9 | 87.5 / 99.0 | 87.0 / 99.0 | 64.6 / 99.5 | 61.4 / 99.8 |
| kerry_park ground truth | 95.2 / 92.3 | 91.1 / 97.4 | 96.3 / 91.0 | 93.3 / 93.6 | 92.2 / 93.6 | 69.4 / 99.3 | 67.1 / 99.1 |
| kerry480 | 98.2 / 83.8 | 94.8 / 86.5 | 99.1 / 83.8 | 96.7 / 86.5 | 96.6 / 86.5 | 78.0 / 98.2 | 76.8 / 98.4 |
| badlands | 100 / 82.4 | 100 / 87.0 | 100 / 82.4 | 100 / 87.0 | 100 / 88.9 | 86.6 / 94.0 | 86.6 / 96.0 |
| mossy railing | 99.3 / 98.1 | 97.7 / 100 | 99.4 / 97.2 | 98.1 / 99.1 | 98.1 / 99.1 | 89.9 / 99.1 | 88.9 / 99.7 |
| gallery sculpture | 96.7 / 91.8 | 93.6 / 95.9 | 97.8 / 91.8 | 95.5 / 95.9 | 95.4 / 95.9 | 80.2 / 98.2 | 79.6 / 99.0 |
| dino toy | 85.6 / 84.0 | 79.1 / 93.6 | 87.4 / 79.8 | 82.2 / 91.5 | 79.6 / 93.6 | 45.4 / 98.5 | 43.0 / 99.5 |
| Christmas tree | 97.8 / 80.6 | 94.2 / 86.1 | 98.6 / 75.9 | 95.6 / 86.1 | 95.5 / 86.1 | 81.6 / 97.3 | 79.8 / 98.0 |
| mean over tracks | 95.6 / 90.0 | 92.2 / 94.1 | 96.5 / 88.5 | 93.7 / 93.4 | 93.2 / 93.8 | 74.5 / 98.2 | 72.9 / 98.8 |
| objective (average of the two) | 92.80 | 93.15 | 92.48 | 93.55 | 93.48 | | |

Held out by reconstruction:

| Held out | Pick on the other seven, plain | Pick, blur-matched | plain `0.65` | plain `0.70` | blur-matched pick | blur-matched `0.70` | blur-matched `0.70` / `0.30` | blur-matched `0.70` / `0.50` |
|---|---|---|---|---|---|---|---|---|
| seoul_bull ground truth | `0.70` / `0.30` | `0.70` / `0.30` | 94.1 | 92.4 | 93.3 | 93.3 | 93.3 | 93.0 |
| kerry_park ground truth | `0.70` / `0.30` | `0.70` / `0.30` | 93.8 | 94.3 | 93.5 | 93.5 | 93.5 | 92.9 |
| kerry480 | `0.70` / `0.30` | `0.70` / `0.30` | 91.0 | 90.6 | 91.6 | 91.6 | 91.6 | 91.5 |
| badlands | `0.65` / `0.30` | `0.70` / `0.30` | 91.2 | 93.5 | 94.4 | 93.5 | 94.4 | 94.4 |
| mossy railing | `0.70` / `0.30` | `0.70` / `0.30` | 98.7 | 98.9 | 98.6 | 98.6 | 98.6 | 98.6 |
| gallery sculpture | `0.65` / `0.30` | `0.70` / `0.30` | 94.3 | 94.8 | 95.7 | 95.7 | 95.7 | 95.6 |
| dino toy | `0.70` / `0.30` | `0.70` / `0.30` | 84.8 | 86.4 | 87.7 | 86.9 | 87.7 | 86.6 |
| Christmas tree | `0.65` / `0.30` | `0.70` / `0.30` | 89.2 | 90.1 | 90.9 | 90.9 | 90.9 | 90.8 |
| mean | | | 92.13 | 92.62 | 93.20 | 92.98 | 93.20 | 92.94 |

On the blur-matched score every fold picks a whole bar of `0.70` with a
middle bar of `0.30`, and with the middle bar off every fold picks `0.70`. On
the plain score the picks are `0.70` / `0.30` on five folds and `0.65` /
`0.30` on three, and the whole bar alone picks `0.70` on all eight: under
alignment to the reference render the plain score moves to `0.70` as well.
The plain score's held-out pick scores 92.51.

**The defaults.** `min_zncc` is `0.70` and `min_zncc_middle` is `0.50`, both
on the blur-matched score. Blur matching is what lets the whole bar rise:
against the plain `0.65` it replaced, the blur-matched `0.70` with the middle
bar off loses 1.8% of the blurred members rather than 5.2%, and 5.6% of the
members whose bitmap is blurred rather than 6.5%, while it turns out 93.6% of
the substitutions in observed images rather than 90.3%, and 59.1% of those
0.7 to 0.85 similar to the true content rather than 45.5%. It loses 5.2% of
the members rather than 3.1%. On the plain score a `0.70` bar loses 9.0% of
the blurred members. The middle bar was chosen at `0.50` by the maintainer;
in this data it changes little. Beside the whole bar of `0.70` the objective
is 93.48 over all the data with the middle bar at `0.50`, 93.55 with it off
and 93.74 at `0.30`, and held out 92.94, 92.98 and 93.20. At `0.50` it turns
out 94.0% of the substitutions in observed images rather than 93.6%,
including 3 of the 6 that are 0.85 or more similar to the true content rather
than 2, for 0.6% more of the members and 0.3% more of the blurred ones. Every
middle bar from `0.30` to `0.55` is within 0.3 point of the bar off; from
`0.60` up the objective falls.

The badlands reconstruction cannot inform the ZNCC bar: every member there
that clears the geometry bars reads at least 0.892 blur-matched (0.855
plain), so no whole bar up to 0.85 loses one, and its fold prefers whichever
bar turns out the most substitutions.

Which rows the objective counts moves the pick between `0.60` and `0.75`, and
`0.70` lies inside that range. On the blur-matched score, with the keep half
over every member and every bar applied, the whole bar alone picks `0.70` on
five folds and `0.75` on three. With substitutions in unobserved images
counted too, it picks `0.70` on all eight. With every member, every
substitution and every bar, it picks `0.60` on five folds and `0.65` on
three. With the similar substitutions alone, it picks `0.75` on five folds
and `0.70` on three.

Member keep with every bar applied is low on some reconstructions for a reason
apart from the ZNCC bars: the self-similarity bar (`2.5`) turns out 10.7% of
the members and 55.3% of the blurred members by itself. Near misses, the true
pixels with the keypoint moved 2 to 6 px, are a separate check of the
geometry bars: the projection bar turns out 17.9% of those 2 to 3 px off,
88.3% of those 3 to 4 px off and 99.0% of those 4 to 6 px off.

The measurement has limits. The substituted squares are pasted unwarped, with
a hard edge. Few substitutions that clear the geometry bars are very similar
to the true content (22 at 0.7 to 0.85 and 6 at 0.85 or above in observed
images), so the shares in those bands rest on few rows, and the middle bar's
effect rests on fewer still. The blur is a fixed width in source px, so it
blurs a small footprint more than a large one. Planted rows are pinned `out`,
so a wrong row that turns `in` and changes the other rows' readings is not
tested. The cluster stage is not measured.

**Where the figures come from.** Every figure above is printed by
[scripts/bench_bars/analyze.py](../../../scripts/bench_bars/analyze.py), run on
the eight per-reconstruction `.jsonl` files that
[scripts/bench_bars/measure.py](../../../scripts/bench_bars/measure.py) wrote
(150 tracks each, sampling seed 20261009) on a build of the measurement's
branch before the bars were switched; the analysis records each file's hash.
The eight reconstructions' paths are in
[scripts/bench_bars/datasets.py](../../../scripts/bench_bars/datasets.py): the
two ground truths are in `test-data`, the six solves are not in the
repository, and one of them, the Christmas tree, is a 30-frame subset of its
solve embedded for the measurement, whose making the file describes. The
[README](../../../scripts/bench_bars/README.md) has the commands.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `min_zncc` | `0.70` | The ZNCC an observation has to reach at the track stage: the blur-matched score of its tile against the stored bitmap. `BENCH_MIN_ZNCC`, measured; not `ClusterRefineParams::default`'s `0.85`, which stays the batch pass's bar. |
| `min_zncc_middle` | `0.50` | The `blur_matched_zncc_middle` an observation has to reach at the track stage. `BENCH_MIN_ZNCC_MIDDLE`, chosen from the same measurement; `0` turns the bar off, and a row with no middle reading clears it (§ "The middle ZNCC"). |
| `cluster_min_zncc` | `0.7` | The achieved template ZNCC an observation has to reach at the cluster stage. `BENCH_CLUSTER_MIN_ZNCC`, not measured. |
| `cluster_min_zncc_middle` | `0.7` | The `zncc_middle` an observation has to reach at the cluster stage. `BENCH_CLUSTER_MIN_ZNCC_MIDDLE`, not measured; `0` turns it off, and a row with no middle reading clears it. |
| `max_shift_px` | `6.0` | How far the correlation peak may sit from where the observation sits, in patch-grid px: the drift from its seed at the cluster stage (the refined position's offset in the seed's keypoint frame, `resolution` grid px across `2 · radius` units), `seed_shift_px` at the track stage; and at the track stage the radius the reading looks for each peak within and how far a fit may move a sighting from where it sat; and how far from the patch's projection a geometry search looks for it. `BENCH_MAX_SHIFT_PX`, the localizer's own search radius; the batch pass keeps its own bar, `ClusterRefineParams::default`'s two times the member's refined scale. The other track-stage distance, to the point's projection, is judged by `max_projection_error_px`. |
| `max_zncc_self_similarity_radius` | `2.5` | The largest ZNCC self-similarity radius an observation's own tile may have, in patch-grid px: `zncc_self_similarity_radius` of the cluster measurement at the cluster stage and of the track measurement at the track stage. `BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS`. The radius reads at most `3`, meaning "3 or more", so a bar of `3` or more turns nothing out; a row with no reading clears it and a `NaN` fails it (§ "The ZNCC self-similarity radius"). |
| `max_projection_error_px` | `40.0` | The largest reprojection error an observation may have, in source-image px: `reprojection_error` where the track is triangulated and `projection_offset_px` before it is. Track stage only. It judges the point as much as the sighting: a mis-triangulated point fails it on every row, the observations that would move the point back among them. `BENCH_MAX_PROJECTION_ERROR_PX`; `0` turns it off, a row with no reading clears it and a `NaN` fails it. The track-at-pixel cascade builds its tracks with it off. |
| `geometry_search_min_relative_zncc` | `0.7` | The fraction of the track's own self-agreement a candidate has to reach for a geometry search to admit it. It judges no observation, so the evaluation, the painting and `apply_thresholds` do not read it. From `ViewSelectParams::default`. |
| `geometry_search_min_relative_zncc_long_move` | `0.85` | The fraction a candidate has to reach as well where the geometry search found it further than half of `max_shift_px` from the patch's projection. It judges no observation either. `BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE`; at or under `geometry_search_min_relative_zncc` it asks nothing more. |

The reading's two memory bounds are not thresholds either: nothing about them is
a verdict on a sighting, and what they decide is what may be asked of the
machine, so they live on `EvaluateOptions` beside the search radius.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `max_seed_offset_px` | `64.0` | How far from the point's projection a seed may sit and still be read, in patch-grid px. Past it the row carries `SeedTooFar` and is left out of the round. |
| `max_cache_bytes` | `256 MiB` | What one round's per-view tiles may take together. A round past it is refused with `TooLarge`, before anything is allocated. |

The finite-versus-bearing test's two knobs are not thresholds either: what
they move is which representation the geometry earns rather than which sightings
are kept, so they live on `FitOptions` and both default to the values the
reconstruction's own passes use.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `sigma_px` | `None` | The per-axis pixel noise the rays are weighted by. `None` is the base's measured reprojection noise (§ "Finite points and bearings"); a given value is used as it is, and one that is not finite and positive is refused. |
| `depth_likelihood_ratio_threshold` | `25.0` | The bar the depth score, the midpoint bound and the point fit's `Λ` are judged against. From `DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD`, which reclassification and discovery decide at. |

The minimum point depth is not an option here: it is the reconstruction's
(`min_point_depth`), the one reclassification places points by, and a bench
that could move it would be a second consumer rule.

The descriptor search has bars of its own, which are not the track's: they say
what the *index* is asked, and nothing about them is a verdict, so they are
`SearchOptions` and not `Thresholds`.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `radius_px` | `DEFAULT_RADIUS_PX`, 128.0 | The constellation's radius around the observation, in source-image px. The constant is what the radius rule gives a full-frame capture at fifty features; a caller that knows its frame and its keypoint count computes its own with `radius_for_feature_count`, which is what the viewer does. |
| `min_inliers` | `8` | Fewest agreeing correspondences an image needs to be found. From `ConstellationParams::DEFAULT`. |
| `constellation` | `ConstellationParams::DEFAULT` | The query's own tunables: `k` neighbours per keypoint, the RANSAC budget and pixel threshold, the scale change a warp may claim, and the `refit` the reported warp is fitted by. Its own `min_inliers` is not read. |

## Implementation notes

**A split re-seats the reference of both halves and drops both templates.** A
cluster's reference is an index into its own observation list, and a split
renumbers both lists; a reference that moved out is pointed at the first
observation the half has left. The template goes with it, because a template is a
cut around one particular reference.

**A `NaN` score clears no bar and is not "unmeasured".** The painting reads a
`NaN` ZNCC as a measured failure and proposes `out` for it, because a round that
produced a `NaN` did run; only an absent measurement is unmeasured. An
evaluation therefore writes `None` where a kernel reported `NaN`: a kernel's
`NaN` means it did not score the row, and storing it as a number would turn a
silence into a refusal.

**The cluster stage's kernel reaches through a borrowed-pyramid entry.** A
pyramid is a decoded image and cloning one copies every pixel, while the bench's
views are borrowed ([`ProjectedImage`]); `refine_cluster_patches_borrowed` is
the same kernel over `&[&ImageU8Pyramid]`, and `refine_cluster_patches` is a
wrapper that collects the references. Nothing about the refinement differs.

[`ProjectedImage`]: ../../../crates/sfmtool-core/src/patch/normal_refine/params.rs

**The triangulation refuses only a coordinate that is not a number.** An
infinite condition number and a point behind one of the observing cameras used
to be refusals here, as they are for every other caller that re-solves one
track; on the bench they are exactly what a track at infinity looks like, and
the classification reads them as the evidence for a bearing (§ "Finite points
and bearings"). Refusing them would take the answer away from the step whose job
it is to give one.

**A commit's absorb list is filtered by what is still live.** A point another
version already deleted is nothing to absorb, and a commit is not the place to
complain about it, so the delete is attempted and a refusal drops the entry
rather than the commit.

## Python bindings

`sfmtool.bench`. The steps are module-level functions. Each takes the
arguments of its Rust step other than the `Progress`, with the fields of an
options or seed struct as arguments of their own, and returns the new track,
bench or reconstruction with the step's report as a dict; the paragraphs
below give each step's arguments and report fields.
Most carry the Rust step's name. The exceptions are `pin_verdict` and
`unpin_verdict`, which are `pin_verdicts` and `unpin_verdicts` and take one
index, a list of indices or `"all"`; `create_track` and `create_cluster`, which
return `(Bench, EditableTrack)` rather than a report; and `evaluate`, which runs
`evaluate` or `evaluate_rendering_bitmap` as its `render_bitmap` keyword says.
`verdicts_if_unpinned`, `bar_checks`, `track_of_point`,
`render_bitmap_in_place`, `score_bitmap`, `bitmap_target`,
`clamp_to_photograph`, `half_width_px`, `classify_track_rays`,
`open_localizer`, the four `*_preconditions` checks, and the methods
`EditableTrack::delete_image`, `drop_out_observations` and `held_reference`
have no binding. `EditableTrack` is a read-only value
class whose observations cross as dicts, with each stage's measurements under
`"cluster"` and `"track"` and a key present exactly when something has measured
it. Verdicts and provenance kinds are the lowercase words (`"in"`, `"out"`;
`"origin"`, `"descriptor"`, `"search"`, `"sweep"`, `"pixel"`, `"point"`).
`EditableTrack.verdict_counts` is `(in, out)`. Refusals are `ValueError` carrying the core sentence.
A step's photograph read that fails (its `Photograph` error), which a
photograph in memory never gives, is a `RuntimeError` carrying the step's
sentence, which names the photograph, or says it is one in memory and carries
the read's message.

`create_track` takes `bench`, `edited` and `point` and, as keyword-only
arguments, `version` and `label`, the two fields of `CreateTrackOptions`:
`version` defaults to `0` and `label` to `None`, which mints the label as the
Rust step does.

`EditableTrack.origin` is the origin dict or `None`, and
`EditableTrack.source` is the provenance dict (`content_xxh128`,
`point_index`, `world_space_unit`) or `None`; a loaded track has the file's
source and no origin.

The patch-file operations are `save_patch` (an editable track, written without
committing it), `save_point_patch` (a point of an `EditedReconstruction`),
`load_patch` (a file read as an editable track and the match report) and
`load_patch_on_bench` (the same, put on a bench). They are specified in
[patch-file.md](patch-file.md).

`create_cluster` takes either `radius_px`, a half-width in that image's pixels,
or `shape`, a 2x2 in keypoint-frame units; `EditableTrack.radius` is the
cluster's radius those units are read over, and is `None` at the track stage.

`duplicate` takes the bench and the label and hands back `(Bench, report)`, as
`split` does; the report carries `label`, `from` and `observation_count`.

`apply_thresholds` takes each bar as a keyword and moves only the ones given, so
a script can differ from the pipeline's default in one number without restating
the others. `commit` takes the reconstruction's name as `node`, which is what
the report's `label` reads; its report carries `changed`, and `replaced` is
absent for the commit that wrote nothing, as it is for one that created.

`refit_points` runs `fit` and the commit's record for every point of an
`SfmrReconstruction` at once and returns the new reconstruction with a report;
it takes `images` and the fit's keywords as `fit` does, and is specified in
[refit-points.md](refit-points.md) § "Python binding".

`evaluate`, `fit` and `set_stage` take `images` the way every patch kernel does
-- a list of `HxW[xC]` `uint8` arrays, one per image of the reconstruction, or a
prebuilt `ImagePyramidSet`. `evaluate` and `fit` take two optional keywords,
`max_seed_offset_px` and `max_cache_bytes`, the two memory bounds above, each
defaulting to the reading's own; the radius the reading looks for each peak in
is the track's `max_shift_px`. `fit` and `set_stage` take the
classification's two knobs as well, `sigma_px` (default `None`, the measured
level) and `depth_likelihood_ratio_threshold` (default 25);
`evaluate` also takes
`render_bitmap` (default `True`), which runs `evaluate_rendering_bitmap`, the
viewer's live evaluation: it renders the bitmap where it is missing or moves
to the rule's pick and scores every row against it before the repaint, so a
script that evaluates after a step judges what the viewer would. It costs
about what a plain reading does, because the render reuses the reading's
tile. `False` runs `evaluate`, which renders nothing: after a step that
leaves the bitmap to be rendered (an unpin that reports `bitmap_pending`,
`set_reference`, a patch move) it scores no row and the bars judge nothing.
`set_stage` takes
the stage as the word `"cluster"` or `"track"`. Their reports are dicts:
`stage`, `measured`, `unmeasured`, `scored`, and `turned_in` and `turned_out`
for what the repaint moved, with `reference` and `elongated` at the cluster
stage and
`at_infinity` with `position` or `direction` and `condition_number` at the track
stage; `placed`, `kept_at_seed`, `clamped_at_reach`, `at_infinity` with
`position` or `direction`,
`condition_number`, `classification` and the reading's own `evaluate` report for
a fit; and
`from`, `to`, `changed`, the upgrade's `fit` report and the downgrade's
`reference` for a stage change. An observation's `"track"` dict carries
`plain_zncc`, `plain_zncc_middle`, `blur_matched_zncc` and
`blur_matched_zncc_middle`, its scores against the bitmap, with
`plain_zncc_grid` and `blur_matched_zncc_grid` as `(3, 3)` float64 arrays,
`seed_shift_px`, and
`reason`, the sentence, where the localizer could not read the row or there is
no `plain_zncc`, and `walked_px` and
`walked_to` (with `walked_plain_zncc`, `walked_plain_zncc_middle`,
`walked_blur_matched_zncc` and `walked_blur_matched_zncc_middle`, the scores
against the bitmap of the tile there, where it was read) exactly when the last
fit refused to walk that sighting and kept its seed, with
`walked_plain_zncc_grid` and `walked_blur_matched_zncc_grid` beside them, and
`clamped_at_reach`, `True`, exactly when the last fit took the keypoint the
step through the track's measured surface held at its reach. A
track-stage dict also
carries the reference view's readings where the row has them:
`viewing_angle_deg`, `tilt_direction_deg`, `coverage`, `clipped_share`,
`pair_zncc`, `cell_deficit` and `bitmap_blur_sigma` as floats,
`sharper_than_bitmap` as a bool,
`pair_zncc_grid` as a `(3, 3)` float64 array, and `reference_view` as a dict
`{"is_reference", "cost", "cost_ratio", "terms", "costliest_term",
"excluded_by"}`: the row's cost and its cost over the pick's,
`terms` a dict of the radius (with `radius_read`), the step on a radius at
the cap (`capped_radius`), the angle factor and the four penalties, the
costliest term by name (`"sharpness"`, `"capped_radius"`, `"angle"`,
`"agreement"`, `"cells"`, `"coverage"`, `"clipped"` or `None`), the exclusion
by name (`"no_tile"`, `"coverage"`, `"back_facing"` or `None`)
([../patch/reference-view.md](../patch/reference-view.md) § "Python bindings").
`EditableTrack.reference_observation` is the reference in use, the row the
stored bitmap is the tile of, or `None`. It is not `EditableTrack::held_reference`,
which has no binding: `set_reference` drops the bitmap unless the row was the
reference already, so right after it `reference_observation` is `None` until
the next render renders the bitmap from that row, and the step's report names
the row. `EditableTrack.reference_view_observation`
is the row the last evaluation's reference-view rule picked, or `None`.
`EditableTrack.bitmap_for_judging` says whether the bitmap is one for judging
only (§ "The stored bitmap's reference"). `EditableTrack.bitmap_pending` says
whether an unpin left the bitmap pending its render (`EditableTrack::bitmap_pending`).
While it does, each read row's `reason` is the `BitmapPending` sentence,
and `evaluate(..., render_bitmap=False)` scores no row.
`set_reference(track, observation)` is *Set as reference*, returning
`(track, {"observation", "was", "changed"})`. The cluster dict carries `zncc`
and `zncc_middle` as floats and `zncc_grid` as a `(3, 3)` float64 array with
`NaN` in a cell with no reading. Both stages' dicts carry
`zncc_self_similarity_radius` and
`zncc_self_similarity_radius_middle` as floats, as a `(3, 3)` float64 array with
`NaN` in a cell with no reading
`zncc_self_similarity_radius_grid`, as a `(2r + 1, 2r + 1)` float64 array
`zncc_self_similarity_surface` with the float `zncc_self_similarity_tolerance`
beside it, as nested dicts `zncc_self_similarity_ellipse` and
`zncc_self_similarity_ellipse_middle` in `get_bench_track`'s shape (`grid_px`,
`image_px` and `patch`, each ellipse `{"axes", "axes_is_at_least",
"major_angle", "matrix"}` with numpy arrays, `patch` as `{"kind", "ellipse"}`
and `None` at the cluster stage), and as a dict of arrays
`zncc_self_similarity_ellipse_grid` (`axes` `(3, 3, 2)`, `axes_is_at_least`
`(3, 3, 2)` bool, `major_angle` `(3, 3)`, `matrix` `(3, 3, 2, 2)`), where there
are ones, and `thresholds` and `apply_thresholds` carry
`min_zncc_middle`, `cluster_min_zncc`, `cluster_min_zncc_middle` and
`max_zncc_self_similarity_radius`.

**The coordinate crosses under the name of whichever it is**, in the reports and
on the track: `EditableTrack.at_infinity` says which, `position` is the world
point and is `None` for a bearing, and `direction` is the unit bearing and is
`None` for a place. A caller that read `position` off a `w = 0` track would be
holding a place one unit from the world origin. A fit's `classification` dict
carries `at_infinity`, `position` or `direction`, `reason` (the lowercase words
`ClassificationReason::name` gives: `"score_cleared"`,
`"midpoint_bound_cleared"`, `"bearing_cost_below_threshold"`,
`"score_below_threshold"`, `"held_point_kept"`, `"no_usable_point"`,
`"bearing_behind_camera"`,
`"left_unusable"`), `sigma_px`, `threshold`, `bearing_cost`, `depth_score`,
`midpoint_bound`, `depth_likelihood_ratio`, `distance`, `min_depth`,
`num_views`, `max_pair_angle_deg` and `text`, the sentence the Action Log
shows.

`translate_patch` takes the displacement `by` as three numbers on the patch's
own `[u, v, n]` axes, and `tilt_patch` the outward normal as three numbers of
any non-zero length; both take the reconstruction. `translate_patch`'s report
carries `by`, `center`, `moved`, `placed`, `changed`, `from_cells`,
`cell_positions`, `cell_positions_reason` and `naming`. It and
`translate_patch_to_pixel` take the keyword `masked_plane_fit`, `None` by default: the `estimate` dict
of a `masked_plane_normal` call that was given
`report_cell_positions=True`, which the binding reads the cell positions
from, as `masked_plane_normal` reads a `warm_start` from a `state` dict.
`cell_positions` is `"not_given"`, `"used"` or `"ignored"`, with
`cell_positions_reason` the reason for the last and `None` otherwise.
`naming` is `None`, or a dict of the `observation`, the `image` and
`reference` (a `bool`) of the observation that named the place, as
`NamingObservation` has them; `translate_patch_to_pixel`'s report carries
the same four keys. A dict
whose `cell_positions` is `None`, or whose `cell_positions`,
`cell_position_images`, `cells_per_side` or `state` is missing or is not
what an estimate holds (an entry of another type, or a count that is
negative or too large), raises `ValueError`: the binding turns every
failure to read an entry into that one exception. `tilt_patch`'s carries
`degrees`, `asked`, `normal`, `stopped` (`None`, or a dict of the
`observation` and `image` whose cap ended the turn), `placed` and `changed`.

The normal steps, in
[bench/normal.rs](../../../crates/sfmtool-py/src/bench/normal.rs), take the
track, the reconstruction and `images` the way `fit` does, and the fields of
their options structs as keywords. Each returns `(EditableTrack,
report)`, the report carrying `normal` (the one the patch now shows), `tilt`
(as `tilt_patch` reports it), `evaluate` (the reading's report),
`surface_discarded`, `text` (the `NormalReport` sentence) and `estimate`, a
dict whose `kind` names the `NormalEstimate`.

`grown_plane_normal` takes `resolution`, the one `GrownPlaneNormalOptions`
setting, defaulting to `GrownPlaneNormalOptions::default()`'s when `None`, and
refuses one `GrownPlaneNormalOptions::check` refuses before it reads a
photograph. Its
`estimate` has `kind` `"grown_plane"` and carries `reference` (an
observation index, or `None`), `working_resolution`, `window_half_widths` (a
list of ints), `outcome` (`"turned"`, `"none_joined"` or `"weak_turn"`),
`normal` (an array, the plane found under `"weak_turn"` too, or `None` when
no view joined), `turn_deg` and `turn_sigma_ratio` (the turn to that plane
and its ratio to `sigma_weak_deg`, or `None`), `agreement`
(`GrownPlaneSequence::agreement`, `None` when no view has a score),
`precision` (`None`, or `sigma_weak_deg`, `sigma_strong_deg`,
`discounted_sigma_weak_deg`, `discounted_sigma_strong_deg` and
`low_confidence`), `turned`, `joined`, `left_out`, `shift_only`, `matched`,
`pairs_kept`, `views`, `trace`, `picks` and `pairs`. `views` holds
one dict per observation whose `kind` names the `GrownPlaneView`:
`"reference"`; `"joined"` with `shift`, `grid_zncc`,
`distance` and `held_zncc`; `"shift_only"` with
`shift` and `grid_zncc`; `"left_out"` with `reason`
(`"under_floor"`, `"stopped_early"`, `"too_far"`, `"held_under_floor"` or
`"no_keypoint"`), `distance` and `held_zncc`; and `"not_attempted"`. `trace` holds one dict per try with
`observation`, `image`, `angle_deg`, `outcome` (`"matched"` or
`"left_out"`), `combined_normal`, `combined_sigma_deg` and `attempts`, each
with `stage_zncc` (a list, `None` for a stage that read no score), `shift`,
`normal`, `grid_zncc`, `sigma_deg` (both `None` for a growth that stopped early at a
window stage), `refusal` (`None`, `"under_floor"` or `"stopped_early"`),
`tilt_start` (`"starting"` or `"combined"`, the plane the growth started
from), `stage_turn_deg` (a float64 array, each fitted window stage's turn,
degrees) and `grid_rounds` (one dict per whole-grid round, with `cap_deg`,
infinite with no cap, `turn_deg` and `zncc`). `picks` holds one dict per pick of the selection, with
`observation`, `image`, `angle_deg`, `offset_direction`, `scale_px`,
`predicted_weak` (`None` for a pick of the first rung, made by angle alone),
`matched`, `rung` (the selection's rung, from 0) and
`sigma_after_deg` (`None` when not matched); `pairs` one per pair of
views matched against each other, with `observations`, `images`,
`angle_deg`, `normal`, `relative_shift`, `zncc`, `sigma_deg`, `distance`,
`kept`, `refusal` (`None`, a `reason` word or `"view_left_out"`) and
`grid_rounds`. Keypoints and vectors are float64 arrays, and a field the
Rust report leaves `None` is `None`. `grown_plane_normal(...,
progress=None)` runs the step under the `sfmtool.progress.Progress` given,
with the GIL released, through `progress::run` with `Watch::AtEvents`
([python-progress.md](../../python-progress.md)): it reports the phase
`grown plane normal` and the phases inside it, its detail phases when the
`Progress` is detailed, and `progress.collected().phases()` reads them after
the call, in the order entered, a phase before the phases inside it, each
with its name, depth, note, start, duration and messages. Cancelling the
`Progress` stops the step with `InterruptedError`, and Ctrl+C stops it at the
next event from the calling thread. The result is the same with or without
a `Progress`.

`masked_plane_normal`, in
[bench/masked_plane_normal.rs](../../../crates/sfmtool-py/src/bench/masked_plane_normal.rs),
takes every `MaskedPlaneNormalOptions` setting as a keyword of the same name,
`start` as `"grown_plane"` or `"given"`, `warm_start` as the `state` dict a
call returned, and `progress` as `grown_plane_normal` does. Its
`estimate` has `kind` `"masked_plane"`;
[masked-plane-normal.md](masked-plane-normal.md) § "Python binding" lists its
fields.

`spin_patch` and `shape_observation` take their numbers directly;
`sight_observation`, `resize_patch`, `translate_patch_to_pixel` and
`resize_patch_to_pixel` take the reconstruction too, because they read an
observation's camera to unproject a pixel or to carry a sighting, and the two
that name an edge name it as the word `"+u"`, `"-u"`, `"+v"` or `"-v"`.
Their reports are dicts of the fields above, with `shape` as a 2x2 array.
`EditableTrack.patch_frame` is what the patch steps are read back through: the
patch as `center`, `u_halfvec`, `v_halfvec` and `w`, the half-vectors being the
axes scaled by the half-extents the way a `.sfmr` stores them, and `None` at the
cluster stage or before anything has fitted one.
`EditableTrack.patch_surface` is the patch surface a commit writes
(§ "The patch surface"), read in the track's patch as it stands
(`TrackPayload::patch_surface_in_frame`): a dict of `patch_surface_status`
(`"unmeasured"` or `"measured"`), `patch_height_codes_y_x` (`(R, R)` `int8`)
and `patch_visibility_y_x_bits` (`(M, ⌈R² / 8⌉)` `uint8`, one packed row per
observation of `observations`, in that order, the default row for an image the
surface holds no bits for), coded as a `.sfmr` file's patch surface is, or
`None` at the cluster stage and for a track that carries none.

`search_descriptors` takes the searched image's keypoints as the two arrays a
`.sift` read gives -- an `(N, 2)` float32 of positions and an `(N, 2, 2)` of
affine shapes, in that file's own row order --, an open
`sfmtool.spatial.LazyKdForest`, and `image_names`, the names of the
reconstruction's images in its order, by which the rows of the index are matched
to them ([sift-index.md § Rows and images](../../gui/sift-index.md#rows-and-images)),
since a call that only queries is given no reconstruction. `radius_px` and `min_inliers` are
keywords beside the constellation query's own; its report is a dict carrying
`observation`, `observation_count`, `image`, `center`, `constellation`, `added`,
`already_in_track`, `sentence` and `matches`, one dict per found image with its
`image`, `inliers`, `correspondences`, `affine`, `pixel` and `found` --
`"added"` or `"already_in_track"` with the observation index that goes with it,
or `"own_image"` -- and `placement`. Its keywords `edited` and `images`, given
together, are the reconstruction and the photographs as `search_geometry` takes
them, and with them the call places what the query added
(§ "Placing a searched candidate"); an `edited` whose images are not those of
`image_names`, in the same order, is a `ValueError`. `placement` is `None` where the patch was
not looked for, else a dict of `found` and, where that is true, `start`
(`"projection"` or `"warp"`), `pixel` and `moved_px`; the report carries
`moved`, `largest_move_px` and `not_found`. It takes a keyword `progress=None`, a
`sfmtool.progress.Progress` that receives the `query index` and `place
candidates` phases and whose
cancel raises `InterruptedError`, and runs on a thread of its own
(`Watch::Polled`), so Ctrl+C stops it with or without one.

`search_geometry` takes the track, the observation to search from, the
reconstruction and `images` the way `evaluate` does, plus the view selector's
`resolution`, `min_valid_fraction`, `min_track_views`, `robust_iters` and
`min_self_agreement` as keywords, each defaulting to the selector's own; the
admission bars stay the track's `geometry_search_min_relative_zncc` and
`geometry_search_min_relative_zncc_long_move`, and the reach its
`max_shift_px`. It
searches a measured track through its surface where the reconstruction holds
patch surfaces at `resolution`. Its report is a dict
carrying `observation`, `observation_count`, `image`, `reference_views`,
`self_agreement`, `added`, `already_in_track`, `moved`, `largest_move_px`,
`refused_at_edge`, `sentence` and `matches`, one dict per admitted image with
its `image`, `zncc`, `pixel`, `projection`, `moved_px` and `found`.

```python
from sfmtool import bench as bench_module
from sfmtool.reconstruction import EditedReconstruction

edited = EditedReconstruction(recon)
bench = bench_module.Bench()
bench, track = bench_module.create_track(bench, edited, point=1207)
track, read = bench_module.evaluate(track, edited, images)   # reads; renders the bitmap if due, repaints unpinned rows
print(read["scored"], "of", track.observation_count, "sightings scored")
track, fitted = bench_module.fit(track, edited, images)      # moves it, then reads it back
print(fitted["placed"], "sightings placed at", fitted["position"])
track, painted = bench_module.apply_thresholds(track, min_zncc=0.9)
edited, report = bench_module.commit(edited, track, node="bull")
print(report["label"])
```

## Testing

Each list below names one test module and the properties its tests hold. Most
modules run over the synthetic textured-plane scene that
[bench/tests/scene.rs](../../../crates/sfmtool-core/src/bench/tests/scene.rs)
builds, wrapped as an `embedded_patches` reconstruction whose stored keypoints
are the exact projections, so what a commit should have written is known to the
pixel. Its bitmap column holds each point's reference view's render, with that
observation recorded as the point's reference, as `sfm embed-patches` writes
them, so a point put on the bench has a bitmap to score its rows against.

### [bench/tests.rs](../../../crates/sfmtool-core/src/bench/tests.rs)

The module's sections, in file order. Labels, item IDs and the sharing between
bench versions are listed in [`bench.md`](bench.md) § "Testing".

**Geometry search.**
- A matching third view whose pose is right is found within a tenth of a pixel
  of the patch's projection and added there, with positive-chirality seed
  geometry, the existing observations are unchanged, and the sentence counts
  no move.
- Repeating the search leaves an `out`, pinned row untouched.
- An explicitly selected `out` row is still part of the reference basis.
- The cluster stage is refused.
- The real call reports all three phases and stops on cancellation without
  returning a partial track.
- A measured track's search scores an image the track has no sighting in
  through its surface, with the default visibility row, and each reference
  observation with its own bits, bit for bit as the view selection through
  those surfaces; on the flat square the score differs
  ([bench/tests/masked_plane_surface.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_surface.rs)).

**Putting a point on the bench.**
- The track is at the track stage with every observation `in` and pinned, and
  carries the stored numbers; the stored confidence is carried as each row's
  score against the bitmap, which the bars judge, and with no localizer
  reading the shift bar does not judge it until the first evaluation.
- A commit writes each row's blur-matched score against the bitmap as its confidence,
  `255` on the reference row, and the plain score plays no part.
- A `sift_files` point can be put on the bench for inspection; a point that is
  not live is refused.

**Verdicts.**
- An observation added at the track stage carries its pixel as its keypoint and
  commits without a fit; one added at the cluster stage carries a seed alone.
- Two observations in one image are never both `in`.
- A verdict set by hand is pinned and its report names what moved.
- An observation past the end is refused.

**The threshold painting.**
- The painting proposes verdicts from the stored measurements, leaves a pinned
  verdict and an unmeasured row alone, and gives one image one `in`.
- `bar_checks` passes and fails each bar, fails a `NaN`, and judges neither a
  missing reading nor the middle bar at `0`; the projection bar reads the reprojection
  error before the projection offset.
- The bars judge the blur-matched score against the bitmap: a row whose
  blur-matched score clears `min_zncc` and `min_zncc_middle` and whose plain
  score does not is kept, and a row whose plain score clears a bar and whose
  blur-matched score does not is turned out. The track stage's bars default
  to `0.70` and `0.50`. A row
  the localizer could not read (no `seed_shift_px`) is judged by the bars that
  have readings, a failing score or projection error turning it `out` and
  passing ones `in`, and the shift bar does not judge it. A row whose ray
  grazes the patch plane is proposed `out` whatever its readings, and a pin
  on it holds.
- On a track with no bitmap no row has a score, each row the localizer read
  says `NoBitmap`, and the evaluation's repaint moves no verdict.
- After an unpin that hands the reference on, each row the localizer read says
  `BitmapPending`, a plain `evaluate` scores none of them against the kept
  bitmap and moves no verdict, and pinning the reference's row again lets it
  score them.
- `verdicts_if_unpinned` gives an unpinned row the painting's verdict, and a
  pinned one, `in` or `out`, with and without a competing sighting in its
  image, exactly what unpinning it and applying the thresholds makes it.
- `unpin_verdicts` hands rows back together, so of two rows of one image the
  better-scoring one takes the image whichever is named first; it changes
  nothing when none of its rows is pinned.
- `pin_verdicts` pins a mix of `in` and `out` rows with neither moving, changes
  nothing when every row is pinned already, and refuses an index past the end.

**Splitting.**
- A split takes exactly the named observations and hands the half it takes off
  back as a cluster; a reference that moved to the other half is re-seated in
  both.
- A half whose every row is `out` still splits: it is a cluster cut around the
  one row it has, and the verdicts travel with the rows.
- An empty list, all of the observations, or an index past the end is refused.

**The commit.**
- Every commit path writes what it should: appending, replacing, absorbing a
  pulled-from point, and the map each of those reports. An origin that names a
  deleted point creates instead, and an `out` row pulled from a point leaves
  that point alone.
- The `rms_reprojection_error` is the root mean square of the measured reprojections and the colour is
  the patch bitmap's centre.
- Each refusal names why: a cluster-stage track, a `sift_files` reconstruction,
  one `in` observation, no position, no bitmap when the base carries the column,
  and a kept observation with no keypoint.
- A commit onto the point that already holds the track writes nothing: ten
  presses after the one that wrote the point leave the value, the indexes and
  the point count where the first left them and report the same point each time.
  The same sightings in another order are the same track.
- An unedited commit of a point whose reference only the display render picked
  writes it again, and a save then names that reference rather than `-1`.
- A sighting turned out, a point taken back, a track with no origin and a
  sighting still to absorb each write again; every column the commit writes is
  moved in turn and each is seen.
- The two columns a first commit of an untouched point rewrites, its colour and
  its error, are asserted as such.

**The evaluation.**
- A fit squares a rectangular frame and keeps its area.
- A track put on the bench from a point fits to what a direct call of the same
  two kernels on the same frame and seeds produces, keypoint for keypoint.
- A reading moves nothing: the position, the frame, the bitmap and every
  keypoint are the same values before and after, and every row comes back with
  both distances.
- An evaluation takes in an added row that clears the bars, turns out an
  unpinned row moved past the shift bar and takes it back in after a fit moves
  it within the bar, and reads a track its own repaint marked without
  repainting it.
- A repaint that turns the picked row `out`, whether by the painting or by
  `set_verdict`, clears that row's standing and pair readings and leaves
  another `in` row picked; one that turns every row `out` leaves no row picked,
  drops the bitmap with its reference row and clears every score; the next
  render is a bitmap for judging, the rows are scored against it, and
  loosening the bar turns rows back `in`, after which a render by the usual
  rule replaces it.
- A track with one `in` row gets a bitmap for judging, and two evaluations in
  a row give it the same bitmap, scores and verdicts; a second row set `in` by
  hand gets the render by the usual rule, and a sighting or a deleted image
  drops the bitmap for judging with every score against it.
- A bitmap for judging re-rendered by a pass with the same `in` rows stands:
  the loop renders it once.
- A bitmap for judging is refused at commit where the reconstruction stores
  bitmaps, and elsewhere commits a point with no reference observation.
- Turning the reference row `out`, sighting it, splitting it off and deleting
  its image each clear every score with the bitmap.
- A point's pinned rows stay `in` whatever the bars say, rows pinned with
  `pin_verdicts` stay where they stood under bars no reading clears, and a
  pinned `out` is scored and left `out`.
- A candidate placed on the plane clears the bar; one placed off every image
  comes back unmeasured with `OffSensor` and its sentence.
- A lone sighting is read as `NoReference` rather than refused.
- A fit aligns every other row to the render of the reference the track holds
  and leaves the reference row's keypoint where it was; after *Set as
  reference* on another row, the next fit aligns the rows to that row's render.
- A downgrade re-seeds every sighting at its keypoint and an upgrade
  triangulates back to within a pixel's worth of where the point was; the round
  trip keeps the patch's axes the same way round, and the stage report states
  the stage once. Setting the current stage reports `changed: false`.
- A cluster started from a pixel spans the radius it was asked for; one started
  from two pixels refines, upgrades and commits a point onto the planted
  surface.

**The refusals.**
- Each refusal names what did not hold: fewer views than images, a track-stage
  fit of one sighting, an observation naming an image with no view (refused by
  the evaluation and by `render_bitmap_in_place`), a track with no frame.
- The three precondition functions give their step's own answer when asked
  alone, which is what makes them safe to ask in front of a decode.
- An observation seeded past `max_seed_offset_px` comes back with `SeedTooFar`,
  carrying its own offset and the bound, while the rest of the round is read as
  it always was; raising the bound past that offset puts the row back in.
- A budget nothing fits in refuses with `TooLarge` naming both numbers, where
  the same track reads at the default budget.

**Duplicating.**
- A duplicate carries every observation and all of the stage's data, drops the
  origin, takes the collision suffix on a second copy of the same track,
  reports the label it took, and leaves the original exactly as it was.
- Its commit creates a point rather than replacing the original's.

**Placing a sighting, and sizing and turning the patch (pixel forms).** The
slide and the edge resize are each run under a pinhole and under a distorting
lens, where they hold exactly and within the lens's inverse-map tolerance
respectively; the bearing's edge resize and the turn are run under the lens.
- A slide lands the dragged sighting under the pointer in the image it was
  dragged in, on a patch turned 50 degrees and with every keypoint first put a
  few pixels off the centre's projection. The displacement lies in the patch's
  own plane, with the normal, the axes and the size untouched; every keypoint
  comes back as its slid point carried by the displacement, `P_i(q_i')`;
  nothing is pinned.
- A pixel named in an image rather than through an observation is read against
  the patch as it stands, and a cluster refuses it.
- A single-keypoint move writes the keypoint, pins that observation and drops
  what was read at the old pixel; moving a cluster sighting keeps the shape it
  is read at.
- An edge resize puts the dragged edge on the pixel the call named and keeps
  the far edge on the pixel it was already on, both on the patch slid onto the
  dragged sighting's keypoint's ray, on the same turned patch with keypoints off
  the centre's projection, with the frame square, and carries every slid point
  by the centre's displacement. The redrawn slid square has both edges there to
  a thousandth of a pixel. The resize
  is arithmetic in the patch's plane, so the lens tolerance is the only error.
  The same holds for a bearing (`w == 0`), whose centre is renormalized. A
  resize about the centre moves both edges and drops what was read over the old
  square.
- A turn keeps both axes' lengths and the normal, moves no sighting, and lands
  the corner under the pixel a drag of that corner would have released on.
- At the cluster stage the edge drag scales the shape by one scalar, so the
  detector's anisotropy survives, moves the sighting by half the change and
  holds the far edge of the parallelogram. A hand-set shape re-seeds the
  sighting and does not pin its verdict.
- Each patch step refuses the stage it does not belong to.

**The scene-unit forms the 3D viewer names.**
- `translate_patch` with a tangential `by` moves the centre by exactly that much
  along `u` and `v` and carries every sighting with it; a mixed `by` moves the
  centre by the sum of its parts, the same as its tangential and normal parts
  taken one call at a time.
- `resize_patch` with an edge named lands that edge at the length given with the
  far edge held and the frame square; with no edge it holds the centre and moves
  no sighting.
- No displacement, and the size the patch already has, are no change in either
  form.
- A bearing takes a tangential `by` and stays on the unit sphere, refuses any
  `by` with a normal part as `AtInfinity`, and holds its far edge through an
  edge resize.
- The pixel form and the scene-unit form, given the same pointer and the
  displacement or half-length it names, leave the patch at one centre and one
  half-length.
- A displacement that is not a finite number, a size that is not a usable
  length and a cluster are each refused in their own words.
- A translation along the normal moves the centre exactly the distance asked
  along the outward normal and leaves the axes, the half-length and the plane's
  orientation where they were. On a patch turned 55 degrees, with every keypoint
  first put a few pixels off the centre's projection, each comes back as
  `P_i(q_i')`, computed from the slid points before the move, and in some
  photograph it parts from `k + P_i(c') - P_i(c)` by more than a tenth of a
  pixel; the sightings move by different amounts.
- A patch pushed out past the cameras leaves every sighting with no keypoint and
  `NoProjection`, turned `out` and unpinned, and drops the bitmap and the
  measurements; a slide that carries some sightings off their photographs turns
  those out and unpins them and leaves the verdict and pin of every other; a
  translation inside the patch's own tolerance reports `changed: false`; a
  distance that is not a finite number, a bearing and a cluster are refused.
- A tilt is the least rotation: its axis is perpendicular to both normals, so
  `u` and `v` keep their components along it and no spin comes with the turn.
  The centre and both half-lengths are untouched, and with every keypoint first
  put a few pixels off the centre's projection, every keypoint comes back
  exactly as it was, with the measurements dropped.
- A tilt asked 89 degrees over stops with its normal exactly `MAX_TILT_DEG`
  from the observation the report names, with no observation past the cap and
  the normal asked for still in the report. A track facing 85 degrees off one
  camera and 69 off the other, so starting outside one cap, is turned back
  inside without being stopped.
- A keypoint many half-lengths off the centre's projection stays where it is
  through an 89-degree request. A sighting never localized takes the projection
  of the moved centre under a translation along the normal, and the centre's own
  projection under a tilt, while a localized one beside it keeps its keypoint. A
  direction that is not one, a
  track at infinity and a cluster are refused, and a tilt onto the normal the
  patch already shows reports `changed: false`.

**Finite points and bearings.** The fixture's scene takes its camera centres
and its plane depth as arguments, with the texture's frequency scaled by the
depth so a plane two hundred units out shows the same detail as one four units
out. Eight cameras stepping by five centimetres at the far plane give a third
of a pixel of parallax over the run, and a ninth camera twenty units to the
side gives real baseline. These fits classify at a stated 0.5 px
(`TEST_SIGMA_PX`), since the exact keypoints would measure a noise level of 0.
- A bearing fits and stays a bearing at the half-extents it had, with every
  sighting within a pixel of where a reading of the same track put it and
  scoring what the reading scored.
- A bearing's per-row ray angle agrees with the direction to a thousandth of a
  degree.
- The near scene's track fits finite and names the test that decided it.
- The same sightings plus the offset camera's promote to a point on the plane,
  with the frame grown by about the observing distance; the eight stored as a
  finite point demote to a bearing, with the frame shrunk by about the distance
  it stood at.
- On a capture whose camera cloud is spread wide while the three cameras that
  see the point stand close to it, a bearing placed at the point, and a point
  moved in depth, look within 3% of their old size in each of those images; a
  point taken to a bearing and back looks within 1% of its old size. With
  nothing to measure in, the extents fall back to the observing distance and
  then to the numbers they had.
- A sighting moved four pixels off with the bar at two grid px keeps its seed,
  carries `walked_px`, a `walked_to` within a pixel of where it was moved from
  and a `walked_plain_zncc`, and is still scored there while the other seven move;
  `sight_observation` at `walked_to` puts its keypoint there, pinned, with the
  walk fields gone.
- The bench's `max_shift_px` defaults to 6, the localizer's own search radius,
  while the cluster refinement's stays its own bar, two times the member's
  refined scale; the bench's ZNCC bars sit below the
  refinement's, and its self-similarity bar sits under the largest radius
  searched, with the refinement's own member gate off.
- A bearing taken down to the cluster stage and back up comes back a bearing at
  the size it was, and commits as a `w = 0` row with a unit direction, a zero
  normal and a zero normal confidence, counted in `infinity_point_count`.
- A slide, an edge drag, a centred resize and a turn each leave a bearing's
  coordinate on the unit sphere, with the payload's coordinate following the
  frame's centre.

**The outcomes of the test.**
- Eight sightings on the far scene, tilted across the run by 0.2 px per camera
  and thrown off that tilt by 1.5 px alternating, have an inverse-depth z above
  4 at a 1 px floor (asserted, so the fixture stays the case it was built for),
  yet the test finds the bearing's cost over the threshold with the depth score
  and the midpoint bound under it, and writes the bearing
  (`ScoreBelowThreshold`). The whole fit writes the bearing too, at the frame
  size it arrived with.
- The far point's exact projections are a point at a stated 0.02 px
  (`ScoreCleared`, about 200 units out) though their z is under 4, and a bearing
  at 0.5 px.
- Rays built by hand cover the rest: a ring of five cameras at 0.04 rad,
  where the score is under the threshold and the bound far over it
  (`MidpointBoundCleared`); parallel rays (`BearingCostBelowThreshold`); a
  minimum depth past the point (`NoUsablePoint`, written as the bearing, or
  `HeldPointKept` when a held place beyond that depth is usable); and two
  cameras facing each other along one line (`BearingBehindCamera`, placed
  between them, and `LeftUnusable` with a minimum depth past both, keeping the
  held place or taking the bearing when none is held).
- The point fit starts from a held place and is exactly `fit_usable_point` from
  it; a held bearing is no start.
- A fit with no `sigma_px` over a fixture whose keypoints sit a third of a pixel
  off alternately classifies at the level the base measures, a clone of the
  value reads the one cached measurement, and `min_depth` is the base's
  `min_point_depth`. The exact fixture measures the keypoint resolution, under
  10⁻³ px, classifies at it and comes back finite.
- A reconstruction holding only a bearing has no level, so a fit there without
  `sigma_px` is `NoNoiseLevel`, as is one given a level of 0.

**A bearing that carries no patch.**
- A `w = 0` point with no stored patch frame is put on the bench as a bearing with a
  unit coordinate and commits back as one; the steps that need a patch refuse
  it in their own words. A `w = 1` point without a patch frame is a place.

**No effect.**
- A patch edit, a cluster edit or a painting that would change nothing reports
  `changed: false` and hands the track back, even though a pixel's round trip
  through a ray and back is not exact.

**The photograph's own bounds.**
- A pixel off the photograph is brought to the nearest pixel inside it, and the
  report carries the pixel it was clamped from.

**What a classification says.**
- Every reason's sentence reads without `NaN`, with the noise level and the ray
  count, and with the distance only for a place; extreme numbers print in
  exponent notation.
- Two sightings of which one gives a ray are `TooFewRays`.

### [bench/tests/keypoints_from_cells.rs](../../../crates/sfmtool-core/src/bench/tests/keypoints_from_cells.rs)

A translation given a masked-plane fit's cell positions, against where the
photographs of synthetic scenes show the place the patch moved to: the
place of the surface on the ray of the naming observation's carried
keypoint, cast from the camera its photograph was taken with, projected by
the camera each other photograph was taken with. The fold scene's fit is
made once and read by every test that uses it.

- **Past a fold.** On a plane that folds 8° away 1.1 half-extents from the
  centre, the patch is moved one patch width across the fold. With the
  positions the three other views' keypoints are within half a pixel of
  that place (0.07 px where the test was written); carried, the worst is
  over 1.2 px (1.48, the least 0.99). The reference's keypoint, the centre
  and every field of the track but the keypoints are those of the carried
  move, and the report counts three.
- **Through wrong poses.** On the textured plane read through poses that
  hold each camera 55 to 70 px across its line of sight and 4% nearer or
  farther along it, with every keypoint where its photograph shows the
  point, the same bars hold for a move of one patch width (0.11 px against
  1.89). The poses are wrong along the line of sight as well as across it
  because a pose moved only across it still carries a keypoint by the
  right amount.
- **Where the fit has no answer.** A move of two patch widths, outside the
  read square, places none and gives the carried track to the bit. A view
  whose row has no match within four cell steps of the place, and an
  observation in an image the positions have no row of, is carried to the
  bit while the
  other two views are placed as they are with every row, and the report
  counts two.
- **A wrong match.** The cell nearest the place put 3 px from its position
  in one view moves that view's keypoint by under 0.05 px (0.016) and no
  other; with the cell kept in the fit it moves it by 0.24 px.
- **Positions that cannot be read.** A row short, two rows of one image,
  and two `in` observations of the track in one image of the fit each give
  the carried track to the bit with `Ignored` and that reason. The track
  with its patch
  turned a degree or resized by a tenth, with the reference's keypoint 1 px
  or another view's 30 px from where the fit read it, uses the positions
  and places three keypoints, and so does one with a second, `out`
  observation in a view's image, which is carried, and one whose only
  observation in a view's image is `out`. With two observations in a
  view's image and both `out`, neither is placed and the report counts
  two. A fit that reported no
  positions gives no `cell_positions_view`.
- **Rows read by image.** With two of the fit's views exchanged in the
  track, the three keypoints placed are within 0.2 px of where their own
  photographs show the place. With one view turned `out` and dropped, so
  that the observations after it are renumbered, the two views left are
  placed within the same bar. Read by the index the fit gave, the exchanged
  views are 0.43 and 0.54 px off.
- **No positions.** Every keypoint of a move with `None` is, to the bit,
  the projection of its slid point carried with the patch, worked out in
  the test from the track before the move, with the keypoints first put
  2 px from the centre's projections so that a carried keypoint is over a
  pixel from the moved centre's projection.
- **A drag through a view of the fit.** `translate_patch_to_pixel` through
  an observation that is a view of the fit and not its reference leaves
  that observation's keypoint the carried one, at the pixel, and places
  the reference and the two other views within half a pixel of where their
  photographs show the place the dragged photograph shows at the pixel
  (0.06 px), where the carried ones are over a pixel from it (1.23).
  Through the reference's image named as such, the three other views are
  placed within the same bar.
- **A drag through an observation the fit has no row of.** With the row of
  the dragged view's image left out of the positions, the dragged sighting
  is carried onto the pixel, the reference is carried and names the place,
  and the two other views are placed within half a pixel of where their
  photographs show it; the report counts two.
- **A drag through an `out` observation.** With the dragged view turned
  `out` and its keypoint 3 px from where the fit read it, the same holds:
  the dragged sighting and the reference are carried, the two other views
  are within half a pixel of the place the reference names, and the report
  counts two.
- **Beside the crease.** Moved half a patch width toward the fold, to 0.1
  half-extents short of it, the three placed keypoints are between 0.15
  and 0.4 px from where the photographs show the place (the worst 0.26)
  and the carried ones under 0.1 px (0.04): the straight fit of the cells
  rounds a crease that crosses its block.
- **Another view names the place.** On the fold's track with the
  observation of the view opposite the reference put after the two other
  views' in the track's list, the observation in the reference's image is
  dropped, turned `out` with its keypoint 3 px from where the fit read it,
  or left never localized. Each time the report names the view opposite the
  reference, which the test works out from the scene's cameras as the one
  nearest the mean direction of the three views that can name the place
  (16° from it where the two others are 26°), and says it is not the
  reference. That view keeps its carried keypoint, and the two other views,
  with the `out` or never-localized observation in the reference's image
  where the track has one, are within half a pixel of where their
  photographs show the place the naming view's shows at its carried
  keypoint (0.07 px where the test was written), where the worst of the
  carried ones is over 0.8 px from it (0.91 for the two other views). The
  choice is
  the same with the rows after the first in each of their six orders, in
  four of which another view's row comes first, and the chosen observation
  is not the earliest that can name the place. A move of zero names the
  same observation. With the reference able to name the place the report
  names it as the reference, and with no positions it names none.
- **A patch at infinity.** The same track made a bearing, the reference's
  observation dropped, has the earliest of the three views name the place,
  where the finite track has the last.
- **A place the naming view's row does not hold.** With the reference's
  observation dropped and the naming view's row given no match within four
  cell steps of the place, the positions are used, the report names that
  view, no keypoint is placed and the track is the carried one to the bit,
  though the two other rows hold the place. The whole rows place two
  keypoints through that view, and the rows with the gap place two through
  the reference's row on the track that has the reference.
- **No observation that can name the place.** With every view of the fit
  turned `out`, and with positions of images the track does not observe,
  the positions are ignored with the reason ``no `in` observation of this
  track is in the image of the fit's reference``. With every view never
  localized, with the reference's observation `out` and the others never
  localized, and with the reference's never localized and the others
  `out`, they are ignored with the reason ``no `in` observation of this
  track in an image of the fit has a keypoint that names the place``. Each
  time the report names no observation and the move gives the carried
  track to the bit, and a move of zero reports the same and changes
  nothing. With every view never localized each has the projection of the
  moved centre, over 0.9 px from the keypoint the positions place on the
  track the fit read.
- **A drag through an observation that cannot name the place.** With the
  reference never localized, a drag through a view turned `out`, and one
  through a view the positions have no row of, each have another view of
  the fit name the place: the report names it, the dragged sighting is
  carried onto the pixel, and the reference's observation and the one
  other view are placed within half a pixel of where their photographs
  show the place. With those other views never localized too, each drag
  ignores the positions with the second reason and gives the carried track
  to the bit, the dragged sighting on the pixel.
- **An observation the move leaves with no keypoint.** Moved three camera
  distances along the direction to the reference's camera less the
  direction to the camera opposite it, the centre is behind the
  reference's camera and in front of the three others: the reference has
  no keypoint, another view names the place, which is outside the read
  square, and the track is the carried one to the bit. Moved to twice the
  reference camera's distance along the line from the centre to that
  camera, the centre is behind every camera and no observation has a
  keypoint: the positions are ignored with the second reason and the track
  is the carried one to the bit.

### [bench/tests/descriptor_search_placement.rs](../../../crates/sfmtool-core/src/bench/tests/descriptor_search_placement.rs)

On the scene of the geometry search's placement tests, with each warp's place
chosen by the test:

- A warp 4 px off is placed within half a pixel of where the photograph shows
  the patch, from the projection with the camera as it was and from the warp's
  place with the camera turned by 16 px, and the same holds of a bearing.
- With the camera turned by 8 px and the warp's place within reach of its
  projection, the search from the projection finds nothing and the one from the
  warp's place finds the patch.
- A candidate found from neither start keeps the warp's place and is counted in
  the sentence, and is found at a larger `max_shift_px`.
- A centre that projects outside the photograph is searched from the warp's
  place, and the patch is found.
- A camera behind the plane is not searched, nor is one turned so that the
  patch's centre is behind it, with the warp's place under 90 degrees from the
  centre's direction.
- At the cluster stage, and on a track whose photographs each cut the patch off,
  the track and the report come back as they went in, the first with no
  photograph named or read.
- In every case the observations before the candidate are unchanged, and the
  candidate keeps its shape, verdict and provenance.
- A report naming an observation the track does not hold, and an image past the
  views, are refused, and a cancel stops the step.

### [bench/tests/geometry_search_placement.rs](../../../crates/sfmtool-core/src/bench/tests/geometry_search_placement.rs)

Where a geometry search puts a candidate, on a textured plane seen by four
cameras of which three observe the point, the fourth turned after its
photograph was taken.

- Turned by 4 px, the view scores under half the track's self-agreement at its
  projection, and is found and added within half a pixel of where its
  photograph shows the patch. The three observations are unchanged, the added
  one keeps the projected shape and carries no reading, and the sentence says
  that it moved and how far.
- With every photograph cutting the patch off, so that the track gives
  nothing to align to, it is added at its projection with the score a selection
  without placement gives it, whatever the bar on a long move, and counts as
  neither moved nor refused at the edge; turned by 4 px it is not admitted.
- Turned by 6.8 px, further than the default reach, it is refused at the edge
  of the search with both bars at zero, and counted; at a `max_shift_px` of 9
  it is found.
- A grainy photograph whose match is between the two bars is admitted where the
  camera is turned by 2 px and refused where it is turned by 4 px, and admitted
  there too with the bar for a long move at zero.
- The view of a bearing (`w = 0`) is found as a finite point's is.
- A placement's reference past the track views is refused, one that names a
  dropped repeat of an image leaves the choice to the rule, and a reach that is
  negative, not a number or infinite does not panic.

### [bench/tests/normal.rs](../../../crates/sfmtool-core/src/bench/tests/normal.rs)

- `normal_preconditions` refuses what the track alone rules out.

### [bench/tests/delete_image.rs](../../../crates/sfmtool-core/src/bench/tests/delete_image.rs)

- `EditableTrack::delete_image` moves observations in later images down by one
  at the same pixels, drops the one in the deleted image, and returns the
  observation map that says so.
- A reference follows its observation and keeps its template; a dropped
  reference is re-seated on observation 0 with its template dropped.
- A track that observes nothing at or past the image comes back as `None`.
- `EditableTrack::drop_out_observations` keeps the `in` observations in their
  images with their pins, follows the reference, re-seats an `out` reference
  with its template dropped, and returns `None` for a track with no `out`
  observation. At the track stage, on the ground truth in
  `reference_view.rs`, the reference follows its row and keeps the bitmap
  while that row stays, and goes with the bitmap and every score when it was
  `out`.

### [bench/tests/reference_view.rs](../../../crates/sfmtool-core/src/bench/tests/reference_view.rs)

- A track of the seoul_bull ground truth, read against its checked-in
  photographs, carries the viewing angle, coverage, clipped share and pair ZNCC
  grid on every row; the reference-view rule picks exactly one row, with
  coverage of at least 0.9 and facing the patch, at the lowest cost, and every
  other row with a cost names its costliest term.
- On the same track, each row's self-similarity readings (radius, middle,
  grid and ellipse) are those of its tile rendered directly: the patch
  anchored on the keypoint, the sampler rule's sampler, and
  `zncc_self_similarity_parts` on the result. The readings are taken on the
  same render the reference view's are, and the check guards them against a
  fault in that render.
- Each row's `pair_zncc` is the median of its row of `member_zncc_matrix`,
  called directly over the `in` rows at the evaluation's resolution and
  sampler.
- A track whose bitmap names no reference observation (a fused mean an older
  file stores, a bitmap from before the reference was recorded, or the render of a row since
  removed) scores every row against that
  bitmap, plain and blur-matched, as the scorer does when called directly.
- On a track with no reference, rendering the bitmap where the track stands
  (`render_bitmap_in_place`) stores the tile of the row the evaluation's
  reference-view rule picks and names that row; the next evaluation scores that row 1 without computing it, and a commit
  writes its place in the stored track.
- A track opened from a file whose reference is an `in` row the rule does not
  pick renders from that reference, and keeps rendering from it after a patch
  step, a sighting of another row, a sighting of the reference row and a fit,
  while each evaluation still reports the rule's pick;
  `evaluate_rendering_bitmap` matches the separate calls there, and a commit
  saves that reference.
- Turning the reference row `out`, or deleting its image, leaves the track
  with no reference, and the next render sets the rule's pick.
- A point's track comes on with every row pinned and keeps its stored
  reference against the rule's pick render after render; unpinning the pick
  and pinning it again does not make it the reference.
- Unpinning the reference row moves the reference to the rule's pick at the
  next render, which renders the bitmap from it and scores the old reference
  against it.
- Unpinning the held reference's row where the rule picks another row keeps
  the bitmap and the reference until the render, clears every row's score
  and moves no verdict (`bitmap_pending`); `verdicts_if_unpinned` proposes nothing for the
  held row beforehand. The next evaluation renders from the pick and its
  verdicts agree with the bars. Unpinning another row leaves the bitmap, and
  unpinning another row while a held reference waits for its render does not
  report `bitmap_pending`. *Set as reference* clears every score with the
  stale bitmap.
- Where the rule alternates between two rows, the rendering loop renders
  from each once and stops with the reference on one and the pick on the
  other, every verdict the bars' on the bitmap returned; a marked evaluation
  carries the rows rendered from, renders only from a row not among them, and
  adds it to the next mark.
- A repaint inside one evaluation that turns the reference row `out` moves the
  bitmap to the rule's new pick in the same call and judges the rows against
  it; the evaluation that reads the marked track again moves nothing.
- With every row unpinned the reference follows the rule's pick at every
  render.
- A point stored at `-1` with a bitmap that names no row (a mean of its
  views' tiles, as an older file can store): a plain reading scores the
  rows against it, an unpin there hands nothing on and clears no score,
  and `verdicts_if_unpinned` proposes as for any track with no held
  reference; the first evaluation that renders renders from the rule's pick
  with every row still pinned and names it, and a commit saves the pick.
  A point no view of which covers its tile whole is rendered from the pick
  too, whatever the pins, and where the pick carries no keypoint the stored
  bitmap stands. A track built on the bench with a bitmap that names no row
  follows the same rule.
- Where the rule finds no `in` row eligible (the patch turned so they see it
  from behind): a bitmap that names a row, with no pin holding it, stands
  with its reference; a track with no bitmap whose every row is back-facing
  gets no bitmap for judging and no row is scored; and one whose `in` rows
  are back-facing while some `out` rows face the patch gets a bitmap for
  judging that is an `out` row's tile, names no reference, and scores every
  row.
- `set_reference` pins the row and drops the stale bitmap; the next render is
  from the row, while the rule's pick is still reported; setting it again
  changes nothing; it is refused on an `out` row and at the cluster stage.
- Every render's reference row reads `1` for the whole, the middle, every cell
  and blur-matched, and every other `in` row reads below `1`.

### [bench/tests/observation_readings.rs](../../../crates/sfmtool-core/src/bench/tests/observation_readings.rs)

- A commit after an evaluation writes each row's readings from it: the ellipse
  in grid px, its flags, the scores as `float32`, `1` for the reference row,
  the cosine of the viewing angle and a zoom with its least at most its most.
- Rendering and reading every observation of the committed reconstruction
  (`read_cloud_observations`) gives the committed rows, to the rounding of the
  frame stored in `f32`.
- A committed point put on the bench carries its stored readings, the
  `float32` scores in place of the byte, and committing it again changes
  nothing.
- A base whose readings stand under other options gets rows with nothing
  measured.

### [bench/tests/colour_residuals.rs](../../../crates/sfmtool-core/src/bench/tests/colour_residuals.rs)

- The residuals of a track just put on the bench equal those
  `colour_residuals_at_views` reads for its point, nothing else of the track
  changes, and an evaluation clears them.
- A row turned `out` leaves the views every residual is taken over; a moved
  keypoint, a wider patch, a missing term and a measured patch surface each
  change what is read.
- Each reason a row has none, a colour model with no calibrated image included;
  a cluster unchanged; and a cancelled read refused.

### [bench/search/tests.rs](../../../crates/sfmtool-core/src/bench/search/tests.rs)

Over a corpus built in the test: a patch planted in three images under two
stated warps, written to a `.kdf` and reopened, so the seed an added row takes
is a number the assertions can name.
- The searched image is never added by its own search.
- The found image's row lands at the observation's pixel and shape under the
  planted warp, as an unpinned `out` with the search's own provenance and inlier
  count.
- An image the track already names is reported and left exactly as it was, pin
  and `out` verdict included.
- A bar no image reaches leaves the track untouched.
- An observation past the end, one with no place in its photograph, and a radius
  holding no indexed keypoint are each refused.

### Elsewhere

- [edited/tests.rs](../../../crates/sfmtool-core/src/reconstruction/edited/tests.rs)
  holds the comparison the no-write commit uses: a record agrees with itself,
  `NaN` columns included, and disagrees with every one-column move of it, each
  by the smallest step the stored representation holds.
- [keypoint_localize/tests.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/tests.rs)
  tests the allocation the memory bounds protect: a buffer of 256 TB comes back
  as `LocalizeError::OutOfMemory` rather than aborting the process, and the
  shift grids refuse a span no machine has the memory for.
- [tests/rust_bindings/bench/test_bench_rust_bindings.py](../../../tests/rust_bindings/bench/test_bench_rust_bindings.py)
  covers the same surface through the bindings, over the 17-image seoul_bull
  solve converted to `embedded_patches`.

## Non-goals

- **Building the SIFT index.** `search_descriptors` takes an open forest;
  making one out of a capture's `.sift` files is the viewer's
  ([`../../gui/track-view.md`](../../gui/track-view.md)) or a script's.
- **Showing the pairwise coherence matrix.** An evaluation scores each
  observation against the stored bitmap. At the track stage it also computes
  member coherence's `k x k` matrix over the `in` rows
  ([`member_zncc_matrix`](../patch/member-coherence-validation.md), read
  through `read_track`) and keeps only each row's median, as
  `TrackMeasurement::pair_zncc`. The track does not keep the matrix itself, so
  nothing can show it as the heat grid on which a track made of two surfaces
  shows as two blocks; that view is proposed in
  [`../../drafts/sfm-explorer-track-editing.md`](../../drafts/sfm-explorer-track-editing.md).
- **Pulling observations in from another point or another item.** The
  `Provenance::Point` a commit absorbs is set by the caller today; the step that
  reads a point's track and adds it (`pull_into_bench_track`) is proposed in
  [`../../drafts/sfm-explorer-track-editing.md`](../../drafts/sfm-explorer-track-editing.md).
- **Bundle adjustment after a commit.** The commit writes a record and nothing
  settles around it.
