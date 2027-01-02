# Operations defined once: `sfmtool-ops`

An operation, or **op**, is one thing a person or a program can do to a
reconstruction or to a track on the bench, such as turning a track's patch to
the normal the photographs show. Each surface of the project (Rust callers,
the viewer, its MCP endpoint, Python and `sfm xform`) needs the same facts
about it: what it is called, what settings it takes, which objects it reads
and writes, and what it reports. `sfmtool-ops` states those facts once per
op, in Rust. An op has an id and a title, **params** (a settings struct whose
schema `sfmtool-params` describes, [params.md](params.md)), **ports** (the
objects it reads and writes, each of a declared **object type**) and
**values** (what its run measured, in the same schema language), and every
op can be run through one type-erased interface that takes its objects and
JSON params and returns its objects and JSON values. A registry lists every
op, and an op **family** lets a param choose any member of the family with
that member's own params.

The ops are the bench's two normal steps (Grown Plane and Masked Plane Normal),
which make up the `track_normal` family, Refine All Normals, whose params
choose one of them, Expand All Track Views, which adds to each point's track
observations in the images that see its patch, found by the geometry and by
the workspace's SIFT index, Prune Covered
Observations, which retires the observations that finer ones cover, Resect
Image, which estimates the pose of one image again, Convert to Patch Surfaces
and Drop Patch Surfaces, which give a reconstruction patch surfaces and discard
them, Drop Colour Model, which resets its colour model, Fill Surface Gaps,
which adds a patch between neighbouring patch surfaces that overlap little, Build
Patch Cover, which replaces the points with a few large patches that together cover the
photographs, Calibrate Colour Model, which fits the colour model to the photographs, and
Calibrate Images Not Calibrated, which fits only the records of the images that the
model holds as not calibrated. The
eleven whose input is a reconstruction, which are all but the normal steps, run
from Python through code that names no op, `sfmtool.ops.run`, with a Python
function per op that calls the same code. Refine All Normals, Expand All Track
Views and Prune Covered Observations run from `sfm xform` through `OpTransform`.
In the viewer and its MCP endpoint the eleven run through such code too,
`start_op`, and the normal steps, which turn one track, through code of their own
([The surfaces](#the-surfaces)). The design in
[drafts/operations.md](drafts/operations.md) proposes deriving the rest of
each surface from the crate.

## Rust API

The crate is [`crates/sfmtool-ops`](../crates/sfmtool-ops/src/lib.rs). It
depends on `sfmtool-core`, `sfmtool-params` and `sfmtool-progress`, and
nothing in the workspace below it depends on it.

```rust
pub enum ObjectType { Reconstruction, Track }
impl ObjectType { pub fn name(self) -> &'static str; } // "reconstruction", "track"

pub trait Object: Any + Send + Sync {
    const TYPE: ObjectType;
    // One map for each sort of element that has one, () for none.
    type Maps: Clone + Debug + Send + Sync + Into<IndexMaps>;
}
// EditedReconstruction is a Reconstruction, whose Maps is ReconstructionMaps;
// EditableTrack is a Track, whose Maps is ().

#[derive(Clone)]
pub struct ObjectValue { /* object type, Arc<dyn Any + Send + Sync> */ }
impl ObjectValue {
    pub fn new<T: Object>(object: T) -> Self;
    pub fn from_arc<T: Object>(object: Arc<T>) -> Self;
    pub fn object_type(&self) -> ObjectType;
    pub fn get<T: Object>(&self) -> Option<&T>;
    pub fn get_arc<T: Object>(&self) -> Option<Arc<T>>;
}

// What a run did on a port that replaces an input, in an op's typed Outputs.
pub enum Replaced<T: Object> {
    Unchanged, // the input stands as it was given
    // only_merged: the run found nothing to change, and the object is the input
    // with its pending edits merged. ReconstructionInput::nothing_changed sets it.
    Next { object: Arc<T>, maps: T::Maps, only_merged: bool },
}
impl<T: Object> Replaced<T> {
    pub fn changed_nothing(&self) -> bool; // Unchanged, or only_merged
}
pub struct ReconstructionMaps { pub points: PointMap }
// The maps of a next version of any object type.
pub struct IndexMaps { /* the points' map, or none */ }
impl IndexMaps { pub fn points(&self) -> Option<&PointMap>; }
// What a run did on any output port, type-erased.
pub enum OutputValue {
    Unchanged, // on a Replaces port
    Next { object: ObjectValue, maps: IndexMaps, only_merged: bool }, // on a Replaces port
    New(Vec<ObjectValue>), // on a New port
}
impl<T: Object> From<Replaced<T>> for OutputValue;

pub struct Port {
    pub name: &'static str,
    pub object_type: ObjectType,
    pub doc: &'static str,
    pub role: Option<PortRole>, // None on an input
}
pub enum PortRole { Replaces(&'static str), New }

pub trait Inputs: Sized {
    const PORTS: &'static [Port];
    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError>;
}
pub trait Outputs {
    const PORTS: &'static [Port];
    fn into_values(self) -> Vec<OutputValue>;
}

pub struct OpMeta {
    pub title: &'static str,     // "Refine All Normals"
    pub task_name: &'static str, // "Refine all normals"
    pub doc: &'static str,
    pub good_for: &'static str,
    pub cancellable: bool,
    pub cost: CostClass,
}
pub enum CostClass { Slow, Fast, SlowToBuildClusterPatches }
impl OpMeta { pub fn summary(&self) -> &'static str; } // the doc's first sentence

pub enum SiftIndexAbsent { NotBuilt, NoFeatures, NotWritable } // core's, re-exported
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    pub cache: &'a WorkspaceCache, // sfmtool_core::workspace::cache's
}
impl<'a> OpContext<'a> { pub fn new(cache: &'a WorkspaceCache) -> Self; }
pub enum PhotographScope { Observed, All }
impl PhotographScope {
    // The images whose photographs a run on this input reads, in order.
    pub fn images(self, input: &EditedReconstruction) -> Vec<usize>;
}

pub struct OpText { pub label: VersionLabel, pub outcome: String, /* a sentence of its own */ }
impl OpText {
    // The run in one sentence: the label, a colon and the outcome, or the op's own.
    pub fn sentence(&self, name: &str) -> String;
}
pub struct VersionLabel { /* the words before and after the name */ }
impl VersionLabel { pub fn with_name(&self, name: &str) -> String; }

pub trait Op: Send + Sync + 'static {
    const ID: &'static str;
    type Params: Params;
    type Inputs: Inputs;
    type Outputs: Outputs;
    type Values: Values;
    fn meta() -> OpMeta;
    fn check_params(params: &Self::Params) -> Result<(), OpError>;
    fn check_inputs(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError>;
    // Provided: check_params, then check_inputs.
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError>;
    fn run(inputs: Self::Inputs, params: &Self::Params, ctx: &OpContext<'_>,
        progress: &Progress<'_>) -> Result<(Self::Outputs, Self::Values), OpError>;
    fn text(params: &Self::Params, values: &Self::Values) -> OpText;
    fn unchanged_text(params: &Self::Params, values: &Self::Values) -> OpText; // provided: `text`, its sentence as its label
}

pub trait DynOp: Send + Sync { // implemented for every Op
    fn id(&self) -> &'static str;
    fn meta(&self) -> OpMeta;
    fn params_schema(&self) -> Schema;
    fn values_schema(&self) -> Schema;
    fn inputs(&self) -> &'static [Port];
    fn outputs(&self) -> &'static [Port];
    fn check_params(&self, params: &Value) -> Result<(), OpError>;
    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError>;
    fn run(&self, inputs: &[ObjectValue], params: &Value, ctx: &OpContext<'_>,
        progress: &Progress<'_>) -> Result<DynRun, OpError>;
}
// Debug writes the id, and two ops are equal when their ids are.
impl Debug for dyn DynOp;
impl PartialEq for dyn DynOp;
pub struct DynRun { pub outputs: Vec<OutputValue>, pub values: Value, pub text: OpText }

#[non_exhaustive]
pub enum OpError {
    Params(ParamsError),
    PortCount { expected: usize, got: usize },
    WrongObjectType { port: &'static str, expected: ObjectType, got: ObjectType },
    NoSuchPoint { path: ParamPath, port: &'static str, point: u32 },
    NoImageGiven { path: ParamPath },
    NoSuchImage { path: ParamPath, port: &'static str, image: usize, image_count: usize },
    TooFewPosedImages { others: usize },
    ResectionRefused { image: String, reason: String },
    ResectionFailed { image: String, problem: String },
    NoClusterPatches(SiftIndexAbsent),
    WorkspaceCache(WorkspaceCacheError), // sfmtool_core::workspace::cache's
    Cancelled,
    Normal(NormalError),
    RefineNormals(RefineNormalsError),
    NoViewSource { path: ParamPath },
    ExpandTrackViews(ExpandTrackViewsError),
    PruneCovered(PruneCoveredError),
    FillSurfaceGaps(FillSurfaceGapsError),
    PatchCover(PatchCoverError),
    ColourCalibration(ColourCalibrationError),
    HoldsPatchSurfaces,
    NoFramesForPatchSurfaces,
    NoPatchSurfaces,
    IdentityColourModel,
    Unsupported(String), // core's refusal, in its words
    Photograph(String),  // a photograph that failed while the run rendered from it
    // `got` says in words what the run gave on the port.
    UnexpectedOutput { op: &'static str, port: &'static str, got: String },
}
impl OpError {
    // Each path into the params moved under `at`, where the caller wrote them.
    pub fn under(self, at: &ParamPath) -> Self;
    // The setting a refusal names, and the reason without the setting's path.
    pub fn setting(&self) -> Option<(ParamPath, String)>;
    // The text with `name` for "the reconstruction", for an error that says what
    // the reconstruction holds or lacks; None for any other.
    pub fn with_name(&self, name: &str) -> Option<String>;
    // Whether the op refused the request, rather than failed while it ran.
    pub fn is_refusal(&self) -> bool;
}

pub mod registry {
    pub static OPS: &[&dyn DynOp];
    pub static TRACK_NORMAL: &[TrackNormalMember];
    pub fn op(id: &str) -> Option<&'static dyn DynOp>;
    pub fn track_normal_member(id: &str) -> Option<&'static TrackNormalMember>;
}

pub use sfmtool_core::bench::TrackNormal; // the family's trait
pub struct TrackNormalFamily; // OpFamily "track_normal", default masked_plane_normal
impl TrackNormalFamily {
    pub fn build(choice: &OpChoice<Self>) -> Result<Box<dyn TrackNormal>, OpError>;
}
pub struct TrackNormalMember { pub op: &'static dyn DynOp, /* build and run */ }
impl TrackNormalMember {
    pub const fn of<T>(op: &'static T) -> Self
        where T: Op<Inputs = TrackInputs, Outputs = TrackOutputs, Values = NormalReport>,
            T::Params: TrackNormal;
    pub fn build(&self, params: &Value) -> Result<Box<dyn TrackNormal>, ParamsError>;
    // As DynOp::run, with typed inputs and values.
    pub fn run(&self, params: &Value, inputs: TrackInputs, ctx: &OpContext<'_>,
        progress: &Progress<'_>) -> Result<(TrackOutputs, NormalReport), OpError>;
}

// The ops: unit structs.
pub struct GrownPlaneNormal;      // grown_plane_normal
pub struct MaskedPlaneNormal;     // masked_plane_normal
pub struct RefineAllNormals;      // refine_all_normals
pub struct ExpandAllTrackViews;   // expand_all_track_views
pub struct PruneCoveredObservations; // prune_covered_observations
pub struct ResectImage;           // resect_image
pub struct ConvertToPatchSurfaces; // convert_to_patch_surfaces
pub struct DropPatchSurfaces;     // drop_patch_surfaces
pub struct DropColourModel;       // drop_colour_model
pub struct FillSurfaceGaps;       // fill_surface_gaps
pub struct BuildPatchCover;       // build_patch_cover
pub struct CalibrateColourModel;  // calibrate_colour_model
pub struct CalibrateUncalibratedImages; // calibrate_uncalibrated_images

pub struct TrackInputs { pub track: Arc<EditableTrack>, pub reconstruction: Arc<EditedReconstruction> }
pub struct TrackOutputs { pub track: Replaced<EditableTrack> } // Replaces("track")
impl TrackOutputs {
    // The turned track; UnexpectedOutput for an unchanged one.
    pub fn into_next_track(self, op: &dyn DynOp) -> Result<Arc<EditableTrack>, OpError>;
}
// The ports of the ops that read one reconstruction and write its next version:
pub struct ReconstructionInput { pub reconstruction: Arc<EditedReconstruction> }
impl Outputs for Replaced<EditedReconstruction>; // Replaces("reconstruction")
impl Replaced<EditedReconstruction> {
    // From an index of the input to the index of the same point in the
    // reconstruction the run returned; the identity for Unchanged, whose input
    // has no pending edits.
    pub fn maps(&self) -> &ReconstructionMaps;
}
// Whether an op's ports are those two.
pub fn edits_one_reconstruction(op: &dyn DynOp) -> bool;
// What a run of such an op did, from the outputs of its DynRun;
// UnexpectedOutput for anything else.
pub fn replaced_reconstruction(op: &dyn DynOp, outputs: Vec<OutputValue>)
    -> Result<Replaced<EditedReconstruction>, OpError>;

#[derive(Params)]
pub struct RefineAllNormalsOptions {
    pub normal: OpChoice<TrackNormalFamily>,
    #[param(advanced)]
    pub point_indexes: Option<Vec<u32>>,
}

// Expand All Track Views' params are core's ExpandTrackViewsOptions:
#[derive(Params)]
pub struct ExpandTrackViewsOptions {
    pub geometry: GeometryViewSourceOptions,
    #[param(label = "SIFT index")] // the sheet's sentence case would give "Sift index"
    pub sift_index: SiftIndexViewSourceOptions,
}
#[derive(Params)]
pub struct GeometryViewSourceOptions {
    pub enabled: bool, // true by default
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc: f64, // 0.7 by default
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc_long_move: f64, // 0.85 by default
}
#[derive(Params)]
pub struct SiftIndexViewSourceOptions {
    pub enabled: bool, // true by default
    #[param(show_if = "enabled", range = 1..=100000)]
    pub constellation_target: usize, // 50 by default
    #[param(show_if = "enabled", range = 3..=100000)]
    pub min_inliers: usize, // the descriptor search's default
}

// Prune Covered Observations' params are core's PruneCoveredOptions, described
// in core/reconstruction/prune-covered-observations.md, Fill Surface Gaps'
// are core's FillSurfaceGapsOptions, described in core/bench/fill-surface-gaps.md,
// Build Patch Cover's are core's PatchCoverOptions, described in
// core/bench/patch-cover.md, and
// Calibrate Colour Model's and Calibrate Images Not Calibrated's are core's
// ColourCalibrationOptions and UncalibratedImageCalibrationOptions, described in
// core/reconstruction/colour-model.md.

// The params of three ops have no fields: ConvertToPatchSurfacesOptions,
// DropPatchSurfacesOptions and DropColourModelOptions.
```

### Why it is shaped this way

- **`Op` is typed, `DynOp` is not.** An op's params, ports and values are
  associated types, so a Rust caller passes and receives the real structs.
  Associated types and a `const ID` make `Op` not object-safe, so the
  registry holds `DynOp`, which a blanket impl gives every `Op`. A surface
  goes through `DynOp`: it reads the params from JSON with
  `Params::from_value`, downcasts each object to its port's Rust type, runs
  the op's `check` and then `run`, and writes the values with
  `Values::to_value`. A wrong count of objects, an object of another type, or
  a param of the wrong type, out of range or unknown is an `OpError`, never a
  panic; a params error carries the param's path (`normal.params.resolution`)
  and an object error the port's name. An index in a param that names no
  point of the input is `OpError::NoSuchPoint`, with both. Params that are
  each valid and together ask for nothing are refused with the path of the
  param to change: `OpError::NoViewSource` names the switch of a source of
  views, `geometry.enabled`, when every source is off.
- **Ports are declared statically.** `Inputs::PORTS` and `Outputs::PORTS` are
  constant slices, so a surface lists an op's ports without running it, and
  `PortRole` says what an
  output is: `Replaces(input)` for the next version of that input, which the
  viewer pushes as a version of the input's node, and `New` for a new
  object. A report is not a port; it is the op's values. At most one output
  replaces a given input, and an output has the name of an input only where it
  replaces that input, which a test checks for every registered op.
- **A run answers each output port on its own, and the cases do not depend on
  the object type.** On a port that replaces an input it gives a `Replaced<T>`:
  `Unchanged`, or `Next` with the object and its maps. On a port of new objects it
  gives the objects, which have no earlier version and so no maps. `Replaced` is
  generic, so no object type's output can lack a case, and only the maps differ:
  `Object::Maps` is a struct of the object type, so an op that leaves out one of
  its maps does not compile. A reconstruction's holds the map of its points; its
  images and cameras have none, and neither have a track's observations.
  `OutputValue` is the same with the types erased, one per port in a `DynRun`.
- **A caller that does not take an output says so with an error.** No registered
  op makes a `New` object or leaves a track unchanged, but the types allow both. The
  surfaces that run any op that edits one reconstruction read its outputs with
  `replaced_reconstruction`, and a caller of a normal step reads the turned track
  with `TrackOutputs::into_next_track`. The first gives `OpError::UnexpectedOutput`,
  which names the op and the port, for an output of another case or object type and
  for another count of outputs, and the second for an unchanged track. Python raises
  it as a `RuntimeError`.
- **`ObjectType` is closed.** Every object type lives in this workspace, so
  a surface matches on it exhaustively and a new type shows every place that
  has to handle it. An `ObjectValue` holds its object behind an `Arc<dyn Any>`
  and its type beside it; the `Object` trait ties each Rust type to its
  object type, so `ObjectValue::new` cannot mislabel one.
- **The checks refuse what the run refuses without reading a file.** A
  command line has settings and no reconstruction yet, so `check_params` takes
  the settings alone. `check` asks it first and then `check_inputs`, and is
  provided, so an op cannot leave the settings out of it. The conditions are
  core's own functions, which the core steps ask too
  (`refine_normals_preconditions`, `expand_track_views_preconditions`,
  `prune_covered_preconditions`, `fill_surface_gaps_preconditions`,
  `build_patch_cover_preconditions`,
  `calibrate_colour_model_preconditions`, `calibrate_uncalibrated_images_preconditions`,
  `track_normal_preconditions`), so a surface
  needs no gate of its own: a reconstruction with no inline keypoints, patch
  frames or posed image is refused before any photograph is decoded. `check`
  costs at most a pass over the observations, and its answer depends on its inputs
  and its settings alone, so a caller may keep it. A check never refuses what a
  run could do. The one refusal that depends on the photographs is Refine All
  Normals' for the memory of a point, which grows with their channels: the
  check judges it at one channel, and the run by the photographs it is given,
  so a run whose check passed can still be refused for memory, before it works
  on any point.
- **An error says whether it is a refusal by its kind.** `OpError::is_refusal`
  is true for what the op refuses in the request, which it refuses again until
  the request changes, and false for a run that failed or was cancelled. A
  surface that treats the two differently asks it, and not when the error came,
  since the memory refusal above comes from the check for some settings and from
  the run for others:

  | `OpError` | A refusal | Not a refusal |
  |---|---|---|
  | `Params`, `PortCount`, `WrongObjectType`, `NoSuchPoint`, `NoViewSource` | all | |
  | `NoImageGiven`, `NoSuchImage`, `TooFewPosedImages`, `ResectionRefused` | all | |
  | `HoldsPatchSurfaces`, `NoFramesForPatchSurfaces`, `NoPatchSurfaces`, `IdentityColourModel`, `Unsupported` | all | |
  | `Photograph` | | all: a photograph's file changed or could not be read after the run opened it |
  | `NoClusterPatches`, `ResectionFailed` | | all: the workspace has no cluster patches and the run could not build them, or the core function could not read what it was given |
  | `Cancelled` | | all |
  | `UnexpectedOutput` | | all: a fault of the op or of its caller |
  | `WorkspaceCache` | | all: a file that is not there or cannot be read, the missing features of another tool than `sfmtool`, a photograph that is not its camera's size, or a cache that does not serve the reconstruction |
  | `Normal` | the track cannot be turned (`ClusterStage`, `NoPatchFrame`, `AtInfinity`, `TooFewObservations`), a `Bad…Option`, and `Evaluate` for a reading that needs too much memory | `Tilt`, any other `Evaluate`, `Photograph`, `Cancelled` |
  | `RefineNormals` | `NoKeypoints`, `NoPatchFrames`, `NoPosedImage`, `ImageOutOfRange`, `BadOption`, `TooLarge`, `PointOutOfRange` | `ViewsMissing`, `Photograph`, `Cancelled` |
  | `ExpandTrackViews` | `NoSource`, `BadMinRelativeZncc`, `BadMinRelativeZnccLongMove`, `BadConstellationTarget`, `BadMinInliers`, `NoKeypoints`, `NoPatchFrames`, `NoPosedImage`, `ImageOutOfRange` | `ViewsMissing`, `SiftIndexImages`, `Photograph`, `Cancelled` |
  | `PruneCovered` | `NoPatchFrames`, `NoKeypoints`, `NoPosedImages`, `BadFootprintFraction`, `ZeroMinObservations`, and `Rule` for a bad ratio or finest radius | `Rule` for rows that the prune built wrongly, `Cancelled` |
  | `FillSurfaceGaps` | `NoKeypoints`, `NoPatchFrames`, `NoPatchSurfaces`, `BadPatchSurface`, `NoPosedImage`, `ImageOutOfRange`, `BadOption`, `BadMaskedPlaneOption` | `ViewsMissing`, `Photograph`, `Cancelled` |
  | `PatchCover` | `NoKeypoints`, `NoPatchFrames`, `NoPosedImage`, `ImageOutOfRange`, `BadColumns`, `BadOption` | `ViewsMissing`, `Photograph`, `Cancelled` |
  | `ColourCalibration` | `NoInlineKeypoints`, `PatchFrames`, `NoPatchFrames`, `NoPosedImage`, `ImageOutOfRange`, `Options` | every other: a photograph that could not be read, a model that the reconstruction cannot store, what a caller of the kernel gave it beside the reconstruction, and `Cancelled` |
- **A run is given the workspace's cache.** Every surface passes in
  `OpContext::cache` the
  [workspace cache](core/workspace/workspace-cache.md) of the reconstruction on the
  op's port, from which a run can ask for photographs, the SIFT index or the cluster patches as it works. A
  caller with photographs in memory makes one with
  `WorkspaceCache::with_photographs`. Every op's `run` receives the context, and the ops
  that read files read them through the cache. Nothing outside an op says which files it
  reads, so a surface runs every op alike, and an op that reads another kind of file
  changes no surface. `PhotographScope::images` is how an op lists the images whose
  photographs it asks for: those of the images that the live points observe, or every
  image's, the input's pending edits included.
- **An op asks for everything it reads before it works.** Expand All Track
  Views first asks for the SIFT index, where its settings switch that source on, with
  `sift_index_and_rest`, which builds what is missing. The index comes before the
  photographs because a build can take minutes, and a photograph that is not there fails
  the extraction of features as it fails the read. Then the `run` of an op asks
  the cache for the photographs with one `read_views`, which decodes in parallel those the
  cache does not hold, and starts its kernel after that. So a photograph that is not
  there fails the run at the cost of one look per file, before anything is decoded, and
  with nothing of the kernel's work lost; and a run decodes each photograph at most once.
  What fails is `OpError::WorkspaceCache`, which holds the cache's error, and a request
  that was cancelled is `OpError::Cancelled`. The op divides its own `Progress` between
  the read and the kernel, half each for a normal step, one part to four for Drop Patch
  Surfaces, and one part to nine for Refine
  All Normals and Expand All Track Views, whose kernels go over every point, and for
  Fill Surface Gaps, whose kernel measures a track per site, Build Patch Cover, whose
  kernel measures a surface at several sizes for each start, Calibrate Colour Model,
  whose kernel fits the model again for each of its held-out and jackknife fits, and
  Calibrate Images Not Calibrated, whose kernel renders views of every point that an image
  not calibrated shares with enough calibrated ones. For Expand
  All Track Views, that is what the request for the index leaves: a quarter of the range where it
  built something, and all of it where it did not. The op writes the phases
  `decode images`, whose note says
  how many photographs were read from disk and how many the cache already had, and
  `read regions`, after the kernel, whose note says how the kernel's reads reached their
  pixels. So a surface that runs it opens neither phase. That holds for
  photographs the caller supplied too, which the phase counts as reused. The run asks
  the op's check before it reads, because a typed caller of `Op::run` may not have.
  `read_views` decodes in a parallel loop of its own, so such an op is not run from inside
  another; Refine All Normals calls the core step of a point, not the op.
- **The op judges the absence of the SIFT index.** The workspace cache answers a request
  for it with the open index or with a `SiftIndexAbsent`: `NotBuilt` where the workspace
  has no index of the reconstruction's images as their `.sift` files are now and the
  cache may not build one, `NoFeatures` where no image has a `.sift` file and none was
  extracted, and `NotWritable` where the files cannot be written
  ([core/workspace/workspace-cache.md](core/workspace/workspace-cache.md#the-sift-index)).
  The crate opens no file and checks no index. An absent index is an answer and not an
  error, because an op with another source switched on can run without the index, and
  reports or refuses as its own contract says. Expand All Track Views is the op that
  reads the SIFT index, and it reports the reason in its values. The cache answers a
  request for the cluster patches in the same way. Resect Image reads them and has no other
  source of the clusters, so with none it fails with `OpError::NoClusterPatches`. Where the
  reconstruction records another feature tool than `sfmtool` and has none of its `.sift`
  files, the request itself fails, and either op with it, as the cache extracts no other
  tool's features.
- **The photographs are not on a port.** The
  kernels borrow each image's camera, pose and decoded photograph as a
  `ProjectedImage<'_>`, which an `Arc<dyn Any>` cannot hold, so the op loads them inside
  its run, and makes the region pool that its kernel's reads reserve from.
  [drafts/operations.md](drafts/operations.md#images-as-a-port) proposes an `ImageSet`
  port for them.
- **A run's values name points by their indexes in the reconstruction it
  returned.** For a `Next` that is the next version, and for an `Unchanged` the
  input, which has no pending edits. So an index in the values can be looked up in the
  reconstruction beside them, whatever the op and whether or not the run changed
  anything. The points' map of `Replaced::maps` leads from an index of the input to
  the index of the same point there, and carries a selection to it.
- **The reconstruction a caller holds after a finished run has no pending
  edits.** An op that edits one reconstruction merges the pending edits of its
  input to work on it, so it gives that merged reconstruction back even where it
  found nothing else to change: a `Next` with the map of the merge, which leads
  each live point to the same point and a deleted or replaced index nowhere.
  `Unchanged` is the answer only where the input had no pending edits: nothing is
  copied, every index names the point it named, and `maps()` gives the identity.
  An op whose run may change nothing answers with
  `ReconstructionInput::nothing_changed`, which decides between the two from the
  merge it is given, so no op holds the rule itself. `DynOp::run` refuses the
  output of a run that breaks it, as `OpError::UnexpectedOutput`: a `Next` with
  pending edits, or an `Unchanged` of an input that has them. That check reads
  whether two values have an overlay and costs nothing that grows with the
  reconstruction. It covers the runs of every surface, but not `Op::run` on a
  typed op.
- **`changed_nothing()` tells a surface that the run found nothing to change**,
  whichever of the two outputs it gave, so that it can say so of a next version
  that is the merge alone. It reads `only_merged` of the output, which the shared
  constructor sets. A flag in the op's text or values would be a second statement,
  made by each op, that could disagree with the output.
- **A value per point, per image or per camera is a `PerElement`**
  ([params.md](params.md#a-value-per-element)), the field type by which a surface
  tells it from the values of the whole run. It holds one entry for each live
  element of the returned reconstruction and no other, keyed by the element's index
  there. That reconstruction has no pending edits, so the indexes run from 0
  without gaps. A run limited to some points, by
  `point_indexes` of Refine All Normals, still has an entry for every live point,
  and the entry of a point it was not asked about says so (`not_asked`).
- **A cancel is one error.** Each op's own cancelled error converts to
  `OpError::Cancelled` in its `From` impl, so a caller of `DynOp` tells a
  cancel from a failure without knowing the op.
- **The op writes its texts.** `Op::text` gives, from the settings and the
  values, the label of the version and a sentence that says what the run did.
  The label is a `VersionLabel`, two pieces of text around a name that only
  the surface has: "Refined the normals of" *name* "with the masked-plane
  normal". `OpText::sentence` puts the two together with a colon; Drop Patch
  Surfaces writes a sentence of its own instead, which has its count before the
  name: "Dropped the patch surfaces of 280 points of bull, discarding 31 measured
  surfaces". `Op::unchanged_text` is the text of a run that changed nothing, whose
  label has to say so, since a history lists the label alone. By default it is
  `Op::text` with its sentence as its label too. Calibrate Colour Model and Calibrate
  Images Not Calibrated, whose sentences
  are hundreds of characters long, add a clause to their short labels instead. Values
  cannot be read back from JSON, so `DynOp` has no such
  function, and a `DynRun` carries the text of its run.
- **An op declares the facts of a run that nothing else says, and no others.**
  `OpMeta::cancellable` says whether a run stops when its `Progress` is
  cancelled: a run that never polls the flag cannot be told from one that has not
  reached a poll yet, so nothing can infer it. `OpMeta::cost` is the **cost
  class**, how long a run takes, by which a surface chooses what a run waits behind.
  It is fixed for each op and never estimated from the input's size. Resect Image is
  `SlowToBuildClusterPatches`: slow where the run would first build the workspace's
  cluster patches or a file they are made from, and fast otherwise.
  `OpMeta::task_name` is the title in sentence case, which names a run in a list of
  runs and inside a sentence; a test checks that it is the title in that case. What
  a run changes is not declared, because the roles of the output ports say it, and
  the viewer reads the kind of a run's Action Log row and its node lock off them
  ([The surfaces](#the-surfaces)). Whether a run is a *quiet* one, which the viewer
  starts by itself, depends on who starts it and is no fact of the op.
- **A family is registered by hand.** Whether a type implements a trait
  cannot be asked at run time, so `registry::TRACK_NORMAL` lists the members
  of the `track_normal` family beside `registry::OPS`. A member is an op
  whose params implement `TrackNormal`; `TrackNormalMember::build` reads its
  params from JSON into that struct and boxes it as a `dyn TrackNormal`, the
  configured op. `TrackNormalFamily` implements `OpFamily`, so the op
  choice's schema lists the members from the registry, each with its own
  params schema. A member's `OpMeta::good_for` says what it is best at, when it
  does poorly or leaves its input as it was, and what it costs beside the other
  members ([params.md § "Alternatives are listed, and their settings given on
  request"](params.md#alternatives-are-listed-and-their-settings-given-on-request));
  an op in no family is no alternative to another, and its text is empty.
- **`TrackNormal` is core's.** Core's Refine All Normals loop,
  `refine_normals_by`, runs whichever step it is given through the trait,
  and core cannot depend on this crate, so the trait is defined in
  `sfmtool_core::bench` and re-exported here
  ([core/bench/refine-normals.md](core/bench/refine-normals.md)).

### Example

```rust
use sfmtool_ops::{registry, replaced_reconstruction, ObjectValue, OpContext};
use sfmtool_params::serde_json::json;
use sfmtool_progress::Progress;

// `cache` is the WorkspaceCache of the reconstruction's workspace.
let ctx = OpContext::new(&cache);
let refine = registry::op("refine_all_normals").expect("registered");
let run = refine.run(
    &[ObjectValue::new(edited)],
    &json!({ "normal": { "op": "grown_plane_normal", "params": { "resolution": 32 } } }),
    &ctx,
    &Progress::none(),
)?;
let output = replaced_reconstruction(refine, run.outputs)?;
if let Some(index) = output.maps().points.forward(5) {
    let points = run.values["points"].as_array().expect("a list");
    let entry = points.iter().find(|entry| entry["index"] == index);
    println!("point 5: {}", entry.expect("a live point")["outcome"]["kind"]);
}
println!("{}: {}", run.text.label.with_name("bull"), run.text.outcome);
```

## The ops

**The normal steps.** Each of the two reads a track and the reconstruction the
track was put on the bench from, and writes the turned track, which replaces
its input track. Its params are the step's own options struct
(`GrownPlaneNormalOptions` and `MaskedPlaneNormalOptions`, which derive
`Params` in core), and its values are the step's `NormalReport`, which derives
`Values`. Its check is the step's own check of its options and
`track_normal_preconditions`: a track at the track stage with a finite patch
frame and two `in` observations, each of whose observations names an image of
the reconstruction. Its run loads the photographs of the images that the
track observes, `in` or not, through the workspace cache as it starts, and
calls the core step function on them with a region pool of its own; every
other image is a one-pixel placeholder. `TrackNormalMember::run` is a member's
run from params as JSON to a typed `NormalReport`, which the viewer uses,
since the values of a `DynRun` leave out the per-cell state it keeps for the
next run. The masked-plane
normal's `warm_start` is no param, so through `DynOp` it is always `None`; a
typed caller that sets it gives the step its state. Its
`report_cell_positions` is no param either, and through `DynOp` always
`false`: it adds a per-cell array to the report that only a typed caller
reads.

**Refine All Normals.** It reads a reconstruction and writes the next version
of it. Its params are `normal`, an op choice of the `track_normal` family
whose default is the masked-plane normal at its defaults, as
`RefineNormalsOptions::default()` is, and `point_indexes`, the points to
refine, `None` for every finite point. Its check of the settings builds the
chosen member and runs the member's check. Its check of the input is
`refine_normals_preconditions`, which also refuses a member whose settings
would hold too much memory for one point of this input even with grey
photographs, and it refuses a
`point_indexes` entry that names no
live point of the input: one deleted or replaced, or past the last. Its run
makes the same check, loads the photographs of the images that some live point
observes through the workspace cache, materialises a reconstruction with
pending point edits, runs `refine_normals_by` with the member and a region pool
of its own, and writes a
reconstruction with no edits. It loads those photographs whatever
`point_indexes` asks for, since the masked plane's colour test needs the
photograph of every image a point observes. Its values are core's
`RefineNormalsReport`.

The input's points and the output's are numbered separately. `point_indexes`
are indexes into the input as it is given, pending edits included, and the
run maps them to the materialised rows with the `RowMap` that
`EditedReconstruction::materialize` returns. The report's `points` go by the
indexes of the output. The two numberings agree for an input with no
pending edits; otherwise a deletion moves the later points down, a replacement
takes the row of the point it replaced, and an added point follows the base's.
The output's map of the points leads from the first numbering to the second.

A run that wrote no point changed nothing (`Replaced::changed_nothing`).
`RefineNormalsReport::changed` decides it: a point
is written where the step turned its normal to another than the stored one, or
where the step discarded the measured patch surface the point held, which the
grown-plane normal does to every measured point it answers for. So a run that turned no normal
and discarded a surface changed the reconstruction, and one whose every turned point
came back as stored did not.

**Expand All Track Views.** It reads a reconstruction and writes the next
version of it, in which each point's track also observes the images that see
the point's patch and that the track's thresholds take in: for every point,
the bench's Geometry Search and descriptor search, the evaluation that
follows them and Commit, with every observation the point has kept
([core/bench/expand-track-views.md](core/bench/expand-track-views.md)). No
observation is removed or moved, and every point keeps its index. Its params
are core's `ExpandTrackViewsOptions`, one group of settings per source of
views, each with a switch `enabled` and the source's own settings beside it.
The sources are `geometry`, with `min_relative_zncc`, Geometry Search's bar
at its default of 0.7, and `min_relative_zncc_long_move`, its bar for a view
found further than half its reach from the projection, at 0.85, and
`sift_index`, the workspace's SIFT index, with the descriptor search's
`constellation_target` and `min_inliers`. Both are on by default. Its check
refuses params whose every source is off with `OpError::NoViewSource`, which
names `geometry.enabled`, the first switch; a setting outside its range is
refused by the params schema when the params are read from JSON, and by the
check as `OpError::ExpandTrackViews` for a typed caller. Its check of the
input is `expand_track_views_preconditions`.

Its run makes the same check and then loads what it reads from the workspace
cache: the SIFT index in a run whose `sift_index.enabled` is set, building it and
the `.sift` files where they are missing and the cache may, and the photographs of
every image in every run, since the evaluation scores each candidate against
them whichever source proposed it. A run with that source off looks for no index
and builds none. An absent index is not a refusal: the run asks the geometry alone
where that is on, and asks no source and changes nothing where it is not,
and the values' `sift_index_skipped` gives the reason (`not_built`, `no_features` or
`not_writable`). Core fails a run
over an index that is not of the reconstruction's images
(`ExpandTrackViewsError::SiftIndexImages`), which the cache never answers with.

It then materialises a reconstruction with pending point edits, runs
`expand_track_views` with a region pool of its own, and writes a reconstruction with
no edits. A run that
adds no observation changes nothing. Its values
are core's `ExpandTrackViewsReport`: one status per point, with
how many candidate images the sources admitted, how many were added and
in which images, how many of them each source or both proposed and on how
many images the sources disagreed, how many the geometry found away from the
projection, how far at most, and how many images it refused at the edge of its
search, how many the index's search found away from the place its warp gives and
how far at most, or why the point was skipped; the totals
over the points, with the count of points skipped for each reason; and
`sift_index_skipped`. Its outcome sentence gives the observations added and
the points that gained one, then the sources asked: "all from the geometry"
or "all from the SIFT index" for one source, the counts from the geometry,
from the SIFT index and from both with the count of disagreements for two,
and for an index that is switched on and absent, that it was not asked and
why; then what the geometry moved and refused at its edge, and what the descriptor
search moved, where there is any.
The statuses go by the indexes of the output.

**Prune Covered Observations.** It reads a reconstruction and writes the next
version of it, without the observations that a finer observation of another
point covers in the same image, and without the points left with too few
([core/reconstruction/prune-covered-observations.md](core/reconstruction/prune-covered-observations.md)).
Its params are core's `PruneCoveredOptions`, its values core's
`PruneCoveredReport`, and it reads no photograph. Its two checks are core's
`PruneCoveredOptions::check` and `prune_covered_preconditions`. A prune that
retires nothing changes nothing. Its values name no point. The
map to a next version leads from the input's points to the kept ones, and from a
dropped point to nothing.

**Resect Image.** It reads a reconstruction and writes the next version of it, in which
one image has a pose estimated again from the tracks and the workspace's cluster patches,
and the points that image observes are triangulated again
([gui/edits/resect-image.md](gui/edits/resect-image.md)). Its params are
`ResectOneImageOptions`: `image_index`, which has no default and is refused with
`OpError::NoImageGiven` when it is left out, and the settings of core's
`ResectImageOptions`. Its values are core's `ResectImageReport`, whose `rotation_deg` and
`translation` are null for an image that had no pose. Its check refuses an image the
reconstruction does not have and one with fewer than three other posed images. The run
asks the cache for the cluster patches with `cluster_patches_and_rest`, before anything
else, which builds the `.sift` files, the index and the cluster patches that are missing.
It reads no photograph itself; a build does. A refused estimate is a refusal of the run
(`OpError::ResectionRefused`), with no output. An accepted one is always a `Next`. The map
leads from the input's points to the kept ones, and from a dropped one to nothing.

**Convert to Patch Surfaces, Drop Patch Surfaces and Drop Colour Model.** Each
reads a reconstruction and writes the next version of it, has no settings, and is
one method of core's `SfmrReconstruction`: `to_patch_surfaces`,
`drop_patch_surfaces`
([core/reconstruction/patch-surface.md](core/reconstruction/patch-surface.md)) and
`drop_colour_model`
([core/reconstruction/colour-model.md](core/reconstruction/colour-model.md#calibrating-storing-and-dropping-the-model)).
The check of each refuses a reconstruction on which it has nothing to do: for the
first, one that holds patch surfaces already, or has no patch frames to state them
against; for the second, one that holds none; for the third, one that holds the
identity colour model. So a run is always a `Next`. Every live point is kept, and the
map leads to its index after the pending point edits are merged.

The values are, for the first, the count of points and the surfaces' `resolution`;
for the second, the count of points, how many were `measured`, and
`bitmaps_and_readings`, which is `nothing_else`, `rendered_again` or `cleared`; and
for the third, the counts of images and cameras, with how many of them the model had
calibrated.

Only Drop Patch Surfaces reads photographs, those of the images some live point
observes, and only where the reconstruction stores patch bitmaps or observation
readings. A photograph that does not exist, cannot be read or is not its camera's
size does not fail the run: it drops the bitmaps and clears the measured points'
readings, and its values and outcome say so. Any other error of the cache fails it.

**Fill Surface Gaps.** It reads a reconstruction and writes the next version of it,
with a measured patch, a fill-in, added between each pair of neighbouring patch
surfaces that look like one surface and overlap little
([core/bench/fill-surface-gaps.md](core/bench/fill-surface-gaps.md)). Its params are
core's `FillSurfaceGapsOptions`, whose two groups for the steps that measure a fill-in,
`masked_plane` and `geometry_search`, are no params, so through `DynOp` they are at
their defaults. Its two checks are core's `FillSurfaceGapsOptions::check` and
`fill_surface_gaps_preconditions`. Its run loads the photographs of the images that some
live point observes, materialises a reconstruction with pending point edits, and runs
`fill_surface_gaps` on that with a region pool of its own. The points are the input's
and then the fill-ins, so the map leads each live point of the input to its place after
the merge, and names the fill-ins as created. A run that writes no fill-in changes
nothing.

Its values are core's `FillSurfaceGapsReport`: the counts, and `sites`, the list of the
sites with what became of the fill-in of each. A site lies between two points and
belongs to neither, so the list is no value per point. It can hold thousands of
entries, and its field is `advanced`, which has the viewer and MCP give its count in the
summary ([below](#the-surfaces)). Its indexes are those of the returned reconstruction.

**Build Patch Cover.** It reads a reconstruction and writes the next version of it, with
the same cameras and images and the patches of a patch cover for its points: a few
patches, each as large as the photographs agree on one surface, that together cover what
they can of the photographs ([core/bench/patch-cover.md](core/bench/patch-cover.md)). Its
params are core's `PatchCoverOptions`, and its two checks core's
`PatchCoverOptions::check` and `build_patch_cover_preconditions`. Its run loads the
photographs of the images that some live point observes, materialises a reconstruction
with pending point edits, and runs `build_patch_cover` on that with a region pool of its
own. No point of the input is in the output, so the map leads every point of the input
nowhere and names every cover patch as created. A run that keeps no patch changes
nothing, rather than giving a reconstruction with no points: its sentence begins `Built
no patch cover of bull`, says how the starts ended and that the points stay.

Its values are core's `PatchCoverReport`: the counts, among them `patches`,
`measured_starts` and the starts by how they ended (`outcomes`), the `cover_share` and
`stop`, and `starts`, the list of the starts with the sizes each was tried at. The list
can be as long as the input has points, and is `advanced`. A start's `source_point` is a
point of the input, which is not in the returned reconstruction, so it is not among the
values; `sfmtool.bench.build_patch_cover` reports it.

**Calibrate Colour Model.** It reads a reconstruction and writes the next version of it,
with the colour model that its own tracks and photographs determine: an exposure and a
colour balance per image, a vignetting curve and a response per camera, and the points'
view-direction terms
([core/reconstruction/colour-model.md](core/reconstruction/colour-model.md#calibrating-storing-and-dropping-the-model)).
Its params are core's `ColourCalibrationOptions`. The views that core can leave out, a
flag per observation, are no setting of the op, which leaves out none. Its two checks are
core's `ColourCalibrationOptions::validate` and `calibrate_colour_model_preconditions`.
Its run loads the photographs of the images that some live point observes, materialises a
reconstruction with pending point edits, and calls
`SfmrReconstruction::calibrate_colour_model` on that with a region pool of its own. An
image that no point observes is given no photograph and is left not calibrated, as it is
with one. No element is added, removed or renumbered but by the merge of the pending
edits. Where the data determine no image, the output holds the identity model.

A run whose model and view-direction terms are those that the merged input holds changed
nothing. The two are compared as a file stores them, with the terms' coefficients rounded to
`float16`, by core's `SfmrReconstruction::stores_same_colour_model`, so that a run on a
reopened file finds the model it was saved with. The figures of a calibration do not say
so, and the op's `unchanged_text` adds `; the colour model is unchanged` to its label, its
outcome and its sentence.

Its values are core's `ColourCalibration` without the model and the points' terms, which
are state of the reconstruction. Eleven of them have an entry per image or per camera
([params.md](params.md#a-value-per-element)).

**Calibrate Images Not Calibrated.** It reads a reconstruction whose colour model a
joint calibration fitted, and writes the next version of it with a record for each image
that the model holds as not calibrated and that its views determine
([core/reconstruction/colour-model.md](core/reconstruction/colour-model.md#calibrating-the-images-that-are-not-calibrated)).
It is for images that were added after Calibrate Colour Model ran, or that it left out:
each is compared with the calibrated images that see the same points, and no calibrated
record, vignetting curve or response changes, where Calibrate Colour Model fits every one
again. Its params are core's `UncalibratedImageCalibrationOptions`, those of the joint
calibration but its rounds and their tolerance. Its two checks are that struct's
`validate` and `calibrate_uncalibrated_images_preconditions`, which refuses what the joint
calibration's refuses, a model with no calibrated image, and one with no other. Its run,
which it shares with Calibrate Colour Model (`run_calibration`), differs in the call of
`SfmrReconstruction::calibrate_uncalibrated_images` alone.

A run that calibrates no image changed nothing. The op's `unchanged_text` adds `; the
colour model is unchanged` to the label, `Calibrated no image of bull`, to the outcome
and to the sentence, which gives the reasons the images were left not calibrated.

Its values are core's `UncalibratedImageCalibration` without the model. Five of them have
an entry per image: what became of it, why it was left not calibrated, its connected set,
its observations used and the standard errors of its record, `null` for an image that was
calibrated already.

## The surfaces

Four surfaces take a value of the `track_normal` op choice from their caller,
build the configured step from the family and run it through
`TrackNormal`. The names, types, defaults and ranges of its settings, and the
refusals, come from the family, so a setting added to a step's options struct
is a setting on each of them:

| Surface | How the choice is given | An example |
|---|---|---|
| MCP: `refine_all_normals`, `fit_bench_track_normal` | the argument `normal`, a JSON object ([gui/mcp-server.md](gui/mcp-server.md)) | `{ "op": "grown_plane_normal", "params": { "resolution": 32 } }` |
| Python: `sfmtool.ops.run("refine_all_normals", …)` | the setting `normal` in `params`, a dict ([core/bench/refine-normals.md](core/bench/refine-normals.md#python-binding)) | `{"normal": {"op": "grown_plane_normal"}}` |
| `sfm xform --refine-normals` | the text form ([params.md](params.md#the-text-form)) | `grown_plane_normal,resolution=32` |

None of them lists every setting up front: each lists the ops with what
they are good for, and gives one op's settings on request, through
`get_choice_settings`, `op_help` and `--op-help`. MCP's reply gives one
level of an op's settings and lists the groups in it, which further calls open;
the others print every setting
([params.md](params.md#alternatives-are-listed-and-their-settings-given-on-request)).

The op id is the one name of a step a caller writes on these surfaces. The
words a report uses for what a step found, such as an estimate's `kind`
`"grown_plane"`, and the masked-plane normal's param `start`, whose values are
`grown_plane` and `given`, are other vocabularies and name no op.

The viewer's buttons and submenu entries run the same members at their defaults,
and the dialog that the submenu's `With Settings...` and Track View's *Normal With
Settings...* open runs them at the settings a person sets in it
([gui/edits/refine-all-normals.md](gui/edits/refine-all-normals.md) § "The
settings dialog"), as `NormalStep`, an op id with its params
([`normal_step.rs`](../crates/sfm-explorer/src/normal_step.rs)). The label of
the version that Refine All Normals pushes, and its Action Log sentence, are
the op's (`Op::text`): `NormalStep::refine_all` gives the op with the step as
its `normal` param, which the viewer's `start_op` runs. For one track `NormalStep`
also passes the masked-plane normal its `warm_start`, which is no param. The
three step functions of `sfmtool.bench`, such as `grown_plane_normal`, call core
and take each setting as a keyword.

**Any op by its id** runs from Python with `sfmtool.ops.run(op_id, reconstruction,
params=None, *, images=None, cache=None, progress=None)`
([ops.rs](../crates/sfmtool-py/src/ops.rs)), which goes through `DynOp` and names
no op:

```python
from sfmtool import ops

done = ops.run("prune_covered_observations", edited, {"ratio": 3})
if done.changed:
    survivor = done.map.forward(old_index)
    print(done.label("bull"), done.outcome, done.values["census"])
    value = done.reconstruction.materialize()[0]
```

- **The input** is an `EditedReconstruction`, whose base is shared with the
  run and not copied, and which is not changed.
- **The result** is an `OpRun`, read by name: `reconstruction`, `changed`,
  `map` (a `PointMap`), `values` (a dict), `outcome` (the op's sentence) and
  `label(name)`, the label of the version with the name of what the op ran on,
  which for a run that changed nothing says so.
  `reconstruction` has no pending edits. `changed` is whether it is another
  reconstruction than the input's, so it is true for a run that found nothing to
  change and merged the input's pending edits; `outcome` says what the run found.
  Where `changed` is false, `reconstruction` holds the input's value in an object
  of its own, since the class can be edited in place, and `map` leads every index to
  itself. A value per point, per image or per
  camera, such as
  `values["points"]` of Refine All Normals, is a list of dicts,
  one per such element of `reconstruction` with the element's `index` there, in order.
- **What the run reads** follows from the settings: Expand All Track Views
  with `sift_index.enabled` off opens no index file.
- **The workspace cache** in the run's context is the caller's, given as `cache`, a
  `sfmtool.workspace.WorkspaceCache` of the reconstruction's workspace, so that calls
  share the photographs' tiles, the mipmaps and the open index; or one the run makes
  for itself at the default budgets. A caller that holds the photographs gives them as
  `images` instead, one decoded image per image or an `ImagePyramidSet`, and the run
  makes its cache of them (`WorkspaceCache::with_photographs`). Both are taken and
  checked alike for every op, so a caller need not know what an op reads. Anything else
  as `cache`, a `PhotographCache` included, is a `TypeError` that names the class.
- **The photographs** are the files `workspace_dir / image_name`, read in colour with
  the workspace cache's `read_views`
  ([core/workspace/workspace-cache.md](core/workspace/workspace-cache.md)). The op
  asks for them inside its run, those of the images it reads. The file of an image that
  the op does not read need not exist. A run given `images` takes those, and reads no
  photograph file.
- **The SIFT index** is loaded where the run reads it, and the caller names none.
  The op asks the workspace cache for the
  index of the reconstruction's images, as their `.sift` files are now
  ([core/workspace/workspace-cache.md](core/workspace/workspace-cache.md#the-sift-index)).
  Where a `.sift` file or the index is missing, **the run builds it in the workspace**.
  A run that is given `images` builds nothing, since it reads no file of the
  photographs, and neither does one whose `cache` was made with `build_missing=False`.
  Where there is none the op learns why. An index file that is no `.kdf` is an `OSError`.
- **The progress** has the phase `find the SIFT index` where the run reads the index,
  with `build SIFT features` and `build SIFT index` after it for what is built, then
  `decode images`, with its count of `images`, where the run reads photographs, then
  the op's own phases, and `read regions` last. A run given `images` has `decode images`
  too, with a note that all were reused. The index comes first because a build can take
  minutes. It has three quarters of the bar where anything is built. Cancelling it, or a
  signal handler that raises, stops the read as it stops the op.
- **What it refuses**: an id that names no op, listing the ids, and an op whose
  ports ask for more than one reconstruction, before it reads the
  settings; then settings the op refuses, named by their path
  (`params.ratio`); then a reconstruction the op refuses, before it reads a
  photograph; then `images` and `cache` together, `images` that are not one per
  image, a `cache` of another workspace where the run asks it for a file, features of another
  tool than `sfmtool` that the run needs and that were not extracted, and a
  photograph that is not its camera's size, but for a file that Drop Patch Surfaces
  reads, which then goes on without photographs. Each is a `ValueError`, and one that `OpError::is_refusal`
  calls a refusal is an `sfmtool.ops.OpRefusedError`, a subclass of it, so a
  caller can tell what the op refused from a photograph of the wrong size.
  `parse_op_text` raises the same type for settings the op does not take. A
  cancelled run is an `InterruptedError`, a photograph that does not exist a
  `FileNotFoundError`, but for Drop Patch Surfaces, and `OpError::Photograph` a
  `RuntimeError`.
- **What it can run** is an op that takes one reconstruction and writes its next
  version. The refusal of another, a normal step, says what it takes and points
  to `sfmtool.bench`, which has a function that does the same.

**Each op that `run` can run is also a function** of `sfmtool.ops`, named by the
op's id ([ops/functions.rs](../crates/sfmtool-py/src/ops/functions.rs)):

```python
done = ops.prune_covered_observations(edited, ratio=3)
done = ops.refine_all_normals(edited, normal={"op": "grown_plane_normal"})
```

The functions are made from the registry when the extension is loaded, and no
code names one, so an op added to the registry has its function.

- **Which ops**: those `run` takes, by their ports: one reconstruction in, its
  next version out (`edits_one_reconstruction`). A normal step also takes a
  track, so it has no function here.
- **The arguments** are `reconstruction` and then, by keyword only, the op's
  settings in the schema's order at the schema's defaults, and `images`, `cache`
  and `progress`, which are those of `run`, on every function. A group of settings
  or an op choice is a dict, as in `params`. A setting could not be given if it
  had the name of one of the other arguments, so a test refuses such a name.
- **The run** is the code `run` calls, so the `OpRun` and the exceptions are the
  same. A keyword that is no setting of the op is refused as an unknown key in
  `params` is, an `OpRefusedError` that names it and lists the settings, and not
  a `TypeError`. A refusal names a setting by its keyword, `ratio` and
  `geometry.min_relative_zncc`, where `run` says `params.ratio`.
- **`help()` and `inspect.signature`** show the arguments with their defaults.
  The docstring is the op's title and doc, then each argument with its type,
  range, unit, default and doc: a group's settings under it, and for an op
  choice its ops with what each is good for, whose settings `op_help` gives. What it
  says of `images`, `cache` and `progress` is the same for every op.

Beside these, `OPS` is the ids in the registry's order. `op_info(op_id)` is a
dict of an op's `id`, `title`, `doc`, `inputs` and `defaults`, every
setting at its default in the schema's order.
`op_help(op_id)` is the text that `sfm xform --op-help`
prints. `parse_op_text(op_id, text)` reads the text form into the `params` of
`run`, with only the settings the text gives, and checks them. Where one setting
of an op is itself an op, as `normal` of Refine All Normals is, both take its
name: `op_help(op_id, "normal")` gives a paragraph for each op it chooses from,
the default first, with what it is good for, and `parse_op_text(op_id, text,
setting="normal")` reads `[OP][,KEY=VALUE]...`, an op and its settings, into
`{"normal": …}`.

**`sfm xform`** runs such an op as an `OpTransform`
([_op.py](../src/sfmtool/xform/_op.py)), which holds the op's id and its
checked settings. An option that runs one is a row of `_TRANSFORM_OPTIONS` with
the op's id, and the name of the setting that the option's value gives where
that is an op, and a Click option for its help:

| Option | The op | Its value | Spec |
|---|---|---|---|
| `--refine-normals` | `refine_all_normals` | the setting `normal`: a normal op and its settings, `grown_plane_normal,resolution=32` | [refine-normals-command.md](cli/reconstruction/xform/refine-normals-command.md) |
| `--expand-track-views` | `expand_all_track_views` | the op's settings, `geometry.min_relative_zncc=0.5` | [expand-track-views-command.md](cli/reconstruction/xform/expand-track-views-command.md) |
| `--prune-covered-observations` | `prune_covered_observations` | the op's settings, `ratio=3` | [prune-covered-observations-command.md](cli/reconstruction/xform/prune-covered-observations-command.md) |

Every such step gets the workspace cache of the `sfm xform` run, whichever op it runs
([xform-command.md § "Photographs"](cli/reconstruction/xform/xform-command.md#photographs)).
A step whose op reads the SIFT index asks that cache for the index of the images as
the steps before left them, so after a step that removes images it is another index,
which the step builds. The step prints
`build SIFT features...` and `build SIFT index...` as each build starts, and a warning
of the run as `Warning: ` and its text. The step prints the op's outcome,
and its description, which the output's metadata records, is the op's title in
sentence case with the settings the option gives, as in `Expand all track views
(geometry.min_relative_zncc=0.5)`. While the run goes, it prints every 5 s how
many images it has read or points it has counted. An `OpRefusedError` from
the run is a usage error, `click.UsageError`, exit status 2, which adds for a
`sift_files` reconstruction that `sfm xform --to-embedded-patches` converts it.
Any other exception is a failure of the step, exit status 1.
`--op-help` takes the id of any op in the registry.

Five options do what an op does through a transform of their own. Three call the method
of `SfmrReconstruction`: `--to-patch-surfaces`, `--drop-patch-surfaces`
([xform-command.md § "Representation"](cli/reconstruction/xform/xform-command.md#representation))
and `--drop-colour-model`
([drop-colour-model-command.md](cli/reconstruction/xform/drop-colour-model-command.md)).
`OpTransform` would change what they print and record, and more: where there is
nothing to drop, the two drops say so and succeed, and the op refuses; and where a
photograph is missing `--drop-patch-surfaces` fails, and the op goes on without
photographs.

The fourth, `--fill-surface-gaps`
([fill-surface-gaps-command.md](cli/reconstruction/xform/fill-surface-gaps-command.md)),
calls `sfmtool.bench.fill_surface_gaps`. It takes two keys that are no settings of the
op, `report`, the path of a JSON file for the report, and `colour_reading`, of the
masked-plane normal, and `OpTransform` has a place for neither. `OpTransform` would also
print the op's sentence in place of the stages and the summary lines, and exit with
status 2 for a reconstruction with no patch surface, where the option exits with 1.

The fifth, `--calibrate-colour-model`
([calibrate-colour-model-command.md](cli/reconstruction/xform/calibrate-colour-model-command.md)),
calls `SfmrReconstruction.calibrate_colour_model`, or `calibrate_uncalibrated_images`
with `images=uncalibrated`. Those are two ops, and `images` chooses between them, where an
option that `OpTransform` runs names one. On a model whose every image is calibrated the
second gives back the model that is held, where its op refuses.

Build Patch Cover has no `sfm xform` option.

All five are to run through `OpTransform`
([drafts/operations.md § "Settled choices"](drafts/operations.md#settled-choices)).

**The viewer** runs such an op with `AppState::start_op(id, &ConfiguredOp)`
([run_op.rs](../crates/sfm-explorer/src/state/edits/run_op.rs)), which names no
op. A `ConfiguredOp` is an op with settings that `DynOp::check_params` has
taken. Every surface of the viewer goes through it:

- **The refusal** is `op_refusal(node, busy, &op)`: the sentence of a busy node or of
  an open camera model proposal, then an op
  this path does not take, by its ports, then the op's own `check` on the value
  at the cursor, as a sentence. A refusal of the op layer's own that says what the
  reconstruction holds or lacks names the node (`OpError::with_name`), and the one of
  Convert to Patch Surfaces for want of patch frames
  adds that Convert to Embedded Patches makes them. Every other refusal is
  the error's own text, the kernel's where the op passes one on, in words that hold on
  every surface. The menu entry, the dialog, MCP and the start
  itself ask it. That the node has no SIFT index or no cluster patches is not among the
  reasons, since the run builds them, and the op decides what a run without one does.
  The menu and the dialogs ask it in every frame they are drawn, and a check can
  cost a pass over the observations, so the node keeps the check's answers
  (`OpRefusals`,
  [refusals.rs](../crates/sfm-explorer/src/state/edits/run_op/refusals.rs)). They
  are kept by the op and its settings, for one `document_serial`
  ([gui/document-model.md](gui/document-model.md)), which moves with every edit,
  undo and redo that changes the reconstruction, a pending point edit's included;
  when it moves, all of them are dropped. The node keeps the answers for the last two
  settings each op was checked at, which are as many as a frame asks about, the
  menu entry's defaults and the open dialog's settings, and they go with the node
  when it closes. The busy sentence and the refusal by the ports are not kept.
- **What the run reads** comes from the node's workspace cache, which the context of
  every run holds. The op loads inside its run, on the worker, and has the whole bar
  and all the phases to itself. Expand All Track Views is always in the slow queue,
  whether it has to build the SIFT index or not. Resect Image is quick where the cluster
  patches are there, so its cost class has the viewer ask the cache when the run is
  started, and the run is in the slow queue where it has something to build
  ([gui/background-tasks.md](gui/background-tasks.md#two-queues)).
  A photograph that cannot be read fails the run in the sentence that the viewer's other
  photometric steps give it, which names the image. The node's workspace
  cache (`AppState::workspace_cache`) is the one that a look for the index uses. The start takes a handle of it, which reads no file of the workspace. The
  SIFT index is the one the workspace has of the node's
  images, which the op asks that cache for on the worker, before the
  photographs, and which that builds where it is missing
  ([core/workspace/workspace-cache.md](core/workspace/workspace-cache.md#the-sift-index)).
  The cluster patches are found and built in the same way.
  That is the answer `sfmtool.ops.run` gets for the same reconstruction. The start
  itself loads nothing; for Resect Image it looks for the cluster patches, to choose the
  queue. A `.sift` file or an index file that cannot be read fails the
  run. When the run ends, however it ended, the node's rows look for what it built, and
  the panels read the node's `.sift` files again where it extracted any. A run that does
  not read the index or the cluster patches neither looks for one nor reads a keypoint.
- **The run** is a background task on a clone of the value at the cursor. What the
  task is comes from the op's declaration (`TaskDescription::of_op`,
  [gui/background-tasks.md](gui/background-tasks.md#two-queues)): its name is the
  op's task name, its queue follows from the cost class, and the kind of its row
  and its node lock from the output ports. A normal step's task on a bench track
  is described in the same way. `OpError::Cancelled` lands as a cancel and any other
  error as a failure, `<operation> of <label> refused: ` and the reason; neither pushes a
  version.
- **Every run that finishes pushes a version**, so one Undo takes back one run
  whatever the run found. A `Next` output is the node's next version, with the
  op's map carrying the selection, the bench's origins and the point ids. The
  version of an `Unchanged` one shares the reconstruction of the version before
  it, as a bench step's version does
  ([gui/document-model.md](gui/document-model.md)): nothing is copied, the
  selection stays, and a node that was clean stays clean. A run that changed
  nothing on a node with pending edits gives a `Next`, the edits merged: a version
  like any other, whose Undo brings the edits back pending. Like any version it
  discards the versions that were undone. The Action
  Log's row is the op's sentence with the node's name (`OpText::sentence`). The
  version's label is the label of the same text (`OpText::label`), which for a run that
  changed nothing says so (`Op::unchanged_text`), and so does the Edit History
  panel. Where such a run merged pending
  edits, both end in `; pending edits merged`, which says what the version holds
  that the one before it does not.
- **The values are kept with the version** the run made, as an `OpRun`
  ([values.rs](../crates/sfm-explorer/src/state/edits/run_op/values.rs)): the
  values of the whole run, with the count of entries in the place of each value
  per element,
  and the entries themselves apart from them. The values schema says
  which value is per element and by which element type (`FieldType::PerElement`), at any
  depth of it. The entries
  are held as JSON text, which takes a fraction of the memory of a tree of JSON
  values, and their bytes count toward the history's budget. When the budget
  releases the version, its entries go with its reconstruction and the values of
  the whole run stay. They last for the session and are not saved with the file.
  A list whose field is `advanced` ([params.md](params.md#attributes))
  is held in the same way, a count in its place and its entries apart as JSON text.
  Its indexes name no one point, so it is read as a whole (`OpRun::list`), and it is
  neither counted toward the budget nor released. There are two such lists: `sites` of
  Fill Surface Gaps, which `get_fill_surface_gaps_report` reads, and `starts` of Build
  Patch Cover, which no surface of the viewer reads and Python's values hold.
- **The menu** has one entry per op, drawn by `show_op_entry`
  ([menus.rs](../crates/sfm-explorer/src/scene_graph/menus.rs)). The rule for an
  op with settings that works on the whole reconstruction and is not a member of an op
  family: it gets one entry, named
  by its title and ending in `...`, which opens its settings dialog, as `Bundle
  Adjust...` does, and no second entry that runs it at its defaults. An op family
  gets a submenu, as `Refine All Normals ▸` is: an entry per member, which runs it
  at its defaults, and `With Settings...`, which opens the family's dialog. The
  dialog of an op first opens at the defaults, so pressing `Run` at once is the
  run at the defaults. The entry's hover text is the
  op's doc and how it runs. The dialog
  ([gui/property-sheet.md](gui/property-sheet.md#the-dialog-of-an-op)) ends a
  camera held in hand on the node before `Run` starts the op, as the family's
  dialog does and as MCP does before the tool of an op. An op with no settings has an
  entry named by its title, with no `...`, which runs it: Convert to Patch Surfaces,
  Drop Patch Surfaces and Drop Colour Model. An op that
  takes one image of the reconstruction, as Resect Image does, has its entry in the image
  menu, and choosing it runs the op on that image at the defaults, with no dialog.

**MCP** has a tool per such op, named by the op's id, with the JSON Schema of its
params and the op's doc or a description written for the tool. It parses to
`Command::RunOp`, a node's label and a `ConfiguredOp`, and runs through `start_op`
([gui/mcp-server.md](gui/mcp-server.md) § "`prune_covered_observations`"). The
tool of Refine All Normals takes the normal step alone, as the bench's tool does,
and `point_indexes` is not among its arguments. The reply has the version, whether
the reconstruction changed (`changed`, true where pending edits were merged and
nothing else changed), the sentence, and the values of the whole run, with
only the count of entries of a long list and of a value per point, per image or per
camera. The tool of Resect Image is `resect_camera_image`, which names the image as the other tools of one image do
(`camera_image`) and takes no setting; its reply is the same. `get_op_values` reads the entries
of the points, images and cameras a call names, for the run that made a version
([gui/mcp-server.md](gui/mcp-server.md) § "`get_op_values`").

The tools of Convert to Patch Surfaces, Drop Patch Surfaces, Drop Colour Model and Fill
Surface Gaps have descriptions written for them. The report of a run of the last is also
read a page at a time, worst first, under the indexes of the version at the cursor, by
`get_fill_surface_gaps_report`
([gui/mcp-server.md](gui/mcp-server.md#get_fill_surface_gaps_report)).

For the viewer and MCP, one more op of this sort is one `show_op_entry` call at its
place in the menu, and one `op_tool` call with its example calls in the catalog.

**Expand All Track Views** is on four surfaces, each of which reads the op's
params, checks them with `ExpandAllTrackViews::check_params` and runs the op
through `Op`. The names, types, defaults and ranges of the settings, and the
refusals, are the op's, so each source of views in
`ExpandTrackViewsOptions` is a group of settings on each:

| Surface | How the params are given | An example |
|---|---|---|
| Python: `sfmtool.ops.run("expand_all_track_views", …)` | the argument `params`, a dict ([core/bench/expand-track-views.md](core/bench/expand-track-views.md#python-binding)) | `{"geometry": {"min_relative_zncc": 0.5}}` |
| `sfm xform --expand-track-views` | the text form ([cli/reconstruction/xform/expand-track-views-command.md](cli/reconstruction/xform/expand-track-views-command.md)) | `geometry.min_relative_zncc=0.5` |
| The viewer: `Expand All Track Views...` on a reconstruction row's menu | a dialog, the property sheet of the params ([gui/edits/expand-all-track-views.md](gui/edits/expand-all-track-views.md) § "The settings dialog") | the *Geometry* section's *Min relative zncc* set to 0.5 |
| MCP: `expand_all_track_views` | the params' keys as arguments beside `reconstruction_label`, each with the params' own JSON Schema ([gui/mcp-server.md](gui/mcp-server.md)) | `{ "reconstruction_label": "seoul_bull", "geometry": { "min_relative_zncc": 0.5 } }` |

The viewer runs the op as the background task `Expand all track views`,
through `start_op`. The dialog and the tool hold no name of a setting: the dialog
draws the sheet of the op's params schema, and the tool advertises and parses by
the same schema.

## Testing

[`tests/normal_text_form.rs`](../crates/sfmtool-ops/tests/normal_text_form.rs)
reads the text form to the configured steps: an op with no settings is its
options struct's default, a setting reaches the step, and an unknown key is
refused; and names that are no op's are refused with the members listed. The
text form itself, over every field type, is tested in `sfmtool-params`
([params.md](params.md#testing)).
[`tests/normal_setting_limits.rs`](../crates/sfmtool-ops/tests/normal_setting_limits.rs)
goes through every numeric setting the two schemas list: each integer has a
limit, a value past a limit is refused at its key, and each setting runs at its
largest value on a short track.
[`tests/normal_working_memory.rs`](../crates/sfmtool-ops/tests/normal_working_memory.rs)
counts what each step holds and checks it against the bound a run over many
points keeps to ([refine-normals.md](core/bench/refine-normals.md#memory)), on
a track of 11 observations and, for the masked plane on its smallest cells, on
one of eight. It asserts that each run does what it is measured for: a view joins the
grown plane; every image's colours are calibrated; and the
masked plane reads its square at the most samples its settings allow, runs at
least two rounds, its first step at least three times the one that would end the
fit, reads by colour where asked, and measures a surface where the value holds
surfaces.
[`tests/normal_ops.rs`](../crates/sfmtool-ops/tests/normal_ops.rs) runs on the
seoul_bull ground truth and its checked-in photographs, loaded once, with the
first point that has eight observations evaluated on the bench and its last
observation then set `out`. It checks that the registry lists every op and the family's
members in order, with consistent ports and params schemas, a task name that is the
title in sentence case, each output replacing
an input of its object type that no other output replaces, or having a name that no
input has; that every member,
and every variant with settings inside the bench's `FitOptions`, says what it
is good for; that each normal op, loading from the files of a workspace that holds the
photographs of the track's images alone, gives the same track, its
normal turned, and the same values bit for bit as its core step called directly
on photographs decoded beforehand, the
estimate of the expected kind, and values that fit its values schema, and that
it does so on photographs the cache was given; that this run decodes each of
those photographs once, in its first phase; that a photograph that is not there,
supplied photographs that are not one per image and a cache of another workspace
each fail the run with the cache's error, which is no refusal, before the step
opens a phase; that a cancel before the run and one while it loads are both
`OpError::Cancelled`; that a
swapped or missing object and a bad, unknown or out-of-range param are refused
by port or by path, on a normal op and on Refine All Normals; that Refine All
Normals' op choice lists the two members with their schemas and defaults to
the masked plane; that Refine All Normals through the typed op and through
`DynOp` gives, for three points, the report and the reconstruction, by its content
hash, of `refine_normals` called directly on photographs decoded beforehand,
with each step (for the masked plane,
points turned by both of its stages), loading from the files of a workspace, each
decoded once, and from photographs the cache was given; that with every point but
one deleted, the deletions pending, it does so in a workspace that holds the
photographs of that point's images alone; that what the cache cannot answer and a
cancel end it as they end a normal op, before the pending edits are merged; that on
an input with deleted, replaced
and added points it refines
the points at the asked indexes of the input, found again in the output by
position, and reports them by the output's indexes; that a run asked only about
points at infinity, on an input with points deleted and replaced, gives the
input merged, with one entry per point at its index there and the two points asked
about among them; which counts of a report
say that a point was written; that its check and its run
refuse a deleted, a replaced and an out-of-range index, the run before it asks for a
photograph; and that the reports'
schemas state no default and no range and write `null` for a measurement the run
did not make.
[`tests/expand_ops.rs`](../crates/sfmtool-ops/tests/expand_ops.rs) runs Expand
All Track Views on the seoul_bull ground truth with one observation taken out
of each of three points' tracks, and, where it loads from files, on eight points of the
solve file in a temporary workspace. It checks that the op's params schema has the
`geometry` group with its switch on and its bar at Geometry Search's default
and the `sift_index` group with its switch on and the descriptor search's
settings; that the check, the check of the params alone and the run refuse
every switch turned off, naming `geometry.enabled`, and a bar out of range by
its path, the run before it loads anything; that the typed op and
`DynOp` give the reconstruction, by its content hash, and the report of `expand_track_views`, with
values that fit the values schema and totals that are the sums of the
per-point statuses; that each observation the report says was added is in
the output and was not in the input; that at least one of the three points
gains back the observation taken out of it; that no point loses or moves
an observation it had; and that an input with a point deletion not yet merged
is materialised first, the output holding the other points with the same
tracks and no edit. A run at a bar of 1, which no image reaches,
gives an input with points deleted and replaced merged, with one status per point at
its index there. In the temporary
workspace it checks that a run which builds the features and the index, one that finds
both, one whose cache was given the photographs, and one with the index's source off
each give the reconstruction and the report of `expand_track_views` called directly on
an index and photographs loaded beforehand, with the phases in order and each
photograph decoded once, and that the last looks for no index and names none; that an
absent index, for each reason, gives
the geometry's per-point statuses with the reason in the values and the
sentence, and with the geometry off gives `Unchanged`, and that a cache that may not
build writes nothing; that a photograph that is not there, also of an image no track
observes, supplied photographs that are not one per image and a cache of another
workspace each fail the run with the cache's error, which is no refusal, as does an input that
records another feature tool and has no `.sift` file; and that a
cancel before the run, in the look, in each build, after the read, and while the run
waits for another run's build is `OpError::Cancelled`, a cancelled build leaving whole
`.sift` files and no index.
[`tests/run_contract.rs`](../crates/sfmtool-ops/tests/run_contract.rs) checks
what a surface relies on for any op, on every op whose one input is a
reconstruction, over seoul_bull's solve file and with no photograph's file read. It
checks that settings are refused with no input at hand; that each input that a
run refuses (no inline keypoints, no patch frames, no posed image, an
observation of an image the value does not hold, too much memory for one
point) is refused by the check with the same error as the run's; that for
memory a run is refused by the channels of the photographs it loads, and
not by those of an image that no point observes; that a context that holds only the
workspace's cache serves every op, and that a cache with no photograph ends a run
that reads them as it loads; the images whose photographs each scope names, for an
input with deleted points too; that a run cancelled before it starts, and one
cancelled at its first stage after a load of its own, are both
`OpError::Cancelled`; that the map of a
prune takes every point of an input with pending edits to the point at the same
position, and the dropped and deleted ones nowhere; that the prune's output,
map and values are the core step's; that a prune which retires nothing says so in
its values and sentence; and the labels and sentences of
each op, which are also the ones the viewer writes; and, for the three ops with no
settings, that the output, map and values are the core method's on a value with
pending edits and a point at infinity, that each refuses a value it has nothing to do
on, and that the drop of patch surfaces clears where a photograph cannot be read, and
asks for none where the value stores nothing to render.
[`tests/fill_surface_gaps_ops.rs`](../crates/sfmtool-ops/tests/fill_surface_gaps_ops.rs)
runs Fill Surface Gaps on a textured plane with two measured patches that are a site, on
photographs the cache is given. It checks that the output and values are the core step's
on the merged value, with and without pending edits and with a point at infinity, and
that the map leads each point to itself and names the fill-in as created; that a run
which writes no fill-in changes nothing; the settings of the schema; the sentence over a
report of several sites; and that the values hold every site. The scene is in
[`tests/support/gap_scene.rs`](../crates/sfmtool-ops/tests/support/gap_scene.rs) and that
report in [`tests/support/gap_report.rs`](../crates/sfmtool-ops/tests/support/gap_report.rs),
which the viewer's tests of the op include.
[`tests/build_patch_cover_ops.rs`](../crates/sfmtool-ops/tests/build_patch_cover_ops.rs)
runs Build Patch Cover on the same scene. It checks that the output and values are the
core step's on the merged value, with and without pending edits and with a point at
infinity, and that the map leads no point of the input to a patch and no patch back; that
a run which keeps no patch leaves the input's points and says so, with pending edits too;
the settings; that a `sift_files` reconstruction is told to convert; the sentence over
reports made without a run; and that the values count the starts.
[`tests/calibrate_colour_model_ops.rs`](../crates/sfmtool-ops/tests/calibrate_colour_model_ops.rs)
runs Calibrate Colour Model on photographs of the demo scene with an exposure of its own
each. It checks that the output and values are the core method's on the merged value, with
and without pending edits and with a point at infinity, and that the model holds the
exposures given; which values are per image and per camera; that a second run changes
nothing and says so, with pending edits too; the settings of the schema and the refusal of
one that a range cannot say; and the label and the sentence over reports made without a
run. On the photographs of `seoul_bull_sculpture`, where some points have a view-direction
term, it checks that a run after a save and a load changes nothing, and that a run on the
same model with one term gone gives a next version that has it.
[`tests/calibrate_uncalibrated_images_ops.rs`](../crates/sfmtool-ops/tests/calibrate_uncalibrated_images_ops.rs)
runs Calibrate Images Not Calibrated on the same scene, over a model that a joint
calibration fitted without one of its images. It checks that the output and values are the
core method's on the merged value, with and without pending edits and with a point at
infinity, that the image's exposure is the one given and every other record is as it was,
and that a second run is refused; which values are per image; that a run on a photograph
white all over changes nothing and says so, with pending edits too; the settings; and the
label and the sentence over reports made without a run. `tests/normal_ops.rs`
checks the same of the normal ops, where it applies to them.
In `tests/run_contract.rs`, `a_finished_run_leaves_no_pending_edits` goes through the
registry and holds every op that edits one reconstruction to the rule on pending edits, on an input
with a moved, an added and a deleted point and a replaced one at infinity, at
settings under which the op changes nothing where it has such settings: the next
version has no pending edits, the map leads each live point to the same point and a
deleted or replaced index nowhere, the values per point go by the next version's
indexes, a run that changed nothing gives the content of the merge alone, and the
same run on that output gives `Unchanged` with the same values. The test
fails for an op that it does not name, until the op's settings that change nothing are
added to it or it is listed as one that changes every input it takes. Resect
Image reads files that the module does not build, so `tests/resect_ops.rs` makes the
same assertions, which the two share in
[`tests/support/pending_edits.rs`](../crates/sfmtool-ops/tests/support/pending_edits.rs).
[`output/tests.rs`](../crates/sfmtool-ops/src/output/tests.rs) runs an op of its own
through `DynOp` that replaces a track and a reconstruction and makes new tracks. It
checks that each port's case arrives in the ports' order with the object itself, its
maps or the new objects; that `replaced_reconstruction` gives the reconstruction
without a copy, or "unchanged" with maps that keep every index; that `DynOp::run`
refuses an op that leaves pending edits, by either output; and that its error
for any other output, and that of `TrackOutputs::into_next_track` for an unchanged
track, name the op and the port. The exception Python raises for that error is checked
through `_kernel_err_cases` ([python-progress.md](python-progress.md#test-support)).
[`tests/resect_ops.rs`](../crates/sfmtool-ops/tests/resect_ops.rs) runs Resect Image in a
workspace of its own ([gui/edits/resect-image.md](gui/edits/resect-image.md#testing)).
[`tests/test_op_surfaces.py`](../tests/test_op_surfaces.py) goes through the
registry and checks that each op runs from Python, through `sfmtool.ops.run` or
a named function of `sfmtool.bench`, that exactly the ops `run` takes have a
function of their own in `sfmtool.ops`, and that each op runs from `sfm xform`,
or that a reason is stated why it does not; and that each op an option runs gives the same
reconstruction and sentence from `sfm xform` as from Python. It also checks the
exit status: 2 for a reconstruction the op refuses, and for a run refused for
memory on each side of what the check knows, by the check at one channel and by
the run at the photographs' three; 1 for a photograph that is missing or of
another size. Two Rust tests of
the viewer go through it for the other surfaces:
`every_op_is_on_the_menu_or_says_why_not`
([scene_graph/tests.rs](../crates/sfm-explorer/src/scene_graph/tests.rs)), which
opens the menu, and `every_op_has_a_tool`
([mcp/tests/catalog.rs](../crates/sfm-explorer/src/mcp/tests/catalog.rs)), which
also compares the tool of each op that `start_op` runs with the op's schema, and
with its doc where the tool has no description of its own.
[`run_op/tests.rs`](../crates/sfm-explorer/src/state/edits/run_op/tests.rs)
checks `start_op` on Prune Covered Observations: the version holds what core
gives at settings that are not the defaults; the version of a run that changes
nothing shares the reconstruction of the one before it, is labelled with the
sentence, leaves a clean node clean and the selection where it was, and is taken
back by one Undo (the version of such a run that merged pending edits is tested with
Refine All Normals, in `tests/refine_all_normals.rs` beside it); a cancelled run pushes no version; the
selection follows the op's map from an input with a deleted point; a run that gives a new
object fails, naming the op and the port, and pushes no version; a refusal is the
op's reason; and an op that takes a track is refused by what it declares.
[`tests/context.rs`](../crates/sfm-explorer/src/state/edits/run_op/tests/context.rs)
beside it checks that a run's context holds the one cache the state keeps for the
node's workspace, for an op that reads no file too.
[`refusals/tests.rs`](../crates/sfm-explorer/src/state/edits/run_op/refusals/tests.rs)
counts the checks behind the refusal: one for the same reconstruction and
settings however often it is asked, and one more, with the answer it gives, after
an edit, its undo and redo or a new base, for other settings or another op, and on
another node. The tests of the two ops that read photographs are beside it, in
[`tests/refine_all_normals.rs`](../crates/sfm-explorer/src/state/edits/run_op/tests/refine_all_normals.rs)
and
[`tests/expand_all_track_views.rs`](../crates/sfm-explorer/src/state/edits/run_op/tests/expand_all_track_views.rs),
the second also checking what is kept with the version, and the SIFT index: a run
that reads it is given the node's, builds it where it is missing, or is told that no
image has features, and one that does not read it reads no keypoints.
[`tests/patch_surfaces.rs`](../crates/sfm-explorer/src/state/edits/run_op/tests/patch_surfaces.rs)
checks the two patch surface ops through `start_op`: the versions, Action Log
sentences, phases, undo and redo, refusals that name the node as it is called when
they are shown, and the refusal while a camera model proposal is open. The tests of Fill
Surface Gaps, in `tests/fill_surface_gaps.rs` beside it, are listed in its spec
([gui/edits/fill-surface-gaps.md](gui/edits/fill-surface-gaps.md#testing)), and those of
Build Patch Cover, in `tests/build_patch_cover.rs`, in its own
([gui/edits/build-patch-cover.md](gui/edits/build-patch-cover.md#testing)). The tests of Drop
Colour Model and the two calibrations are in `state/edits/colour_model/tests.rs`
([gui/edits/drop-colour-model.md](gui/edits/drop-colour-model.md#testing),
[gui/edits/calibrate-colour-model.md](gui/edits/calibrate-colour-model.md#testing)).
[`values/tests.rs`](../crates/sfm-explorer/src/state/edits/run_op/values/tests.rs)
finds the values per element of a report that holds them at the top, in an option,
in a list and in a variant, and an `advanced` list, and checks that the records of an
element are those of its element type, and that a release drops the
entries per element alone.
[`op_settings_prompt/tests.rs`](../crates/sfm-explorer/src/op_settings_prompt/tests.rs)
checks what the op's dialog says, runs and refuses, and that `Run` commits a
camera held in hand before the op starts; and
[`mcp/tests/edit.rs`](../crates/sfm-explorer/src/mcp/tests/edit.rs) that the
tool's version holds what core gives, that it answers `changed: false` for a run
that changes nothing and `changed: true` for one that only merged pending edits, that the
reply has the values of the run with a count for a
value per element, that a refused setting is named by its path, and that the
tool too commits a held camera first.
[`mcp/tests/op_values.rs`](../crates/sfm-explorer/src/mcp/tests/op_values.rs)
checks `get_op_values`.
[`test_ops_rust_bindings.py`](../tests/rust_bindings/ops/test_ops_rust_bindings.py)
checks what `run` gives and refuses, on Prune Covered Observations, and
`op_info`, `op_help` and `parse_op_text`. On six points of the seoul_bull
ground truth and the two ops that read photographs, it checks that a run gives
one answer whether it reads the files itself, through the caller's cache, or is
given the photographs; that runs on one cache decode each photograph once; that every
op takes `images` or `cache` and refuses both together, also one that reads neither;
that a `PhotographCache` as `cache` is a `TypeError` that names `WorkspaceCache`, and
a cache of another workspace a `ValueError`; that an `OpRefusedError` is raised for each refusal and
for no failure; that it decodes the photographs of the op's scope and no
others, a deleted point's left out; that a missing file and one of another size are
refused, and the settings and the reconstruction before
any file is read; the phases of a run, the count and the note of its read, with files
and with `images`, and a cancel in it; and that
what the cache cannot answer inside a run is the exception of
reading the photographs, and no `OpRefusedError`, before the run works on a point.
[`test_op_functions_rust_bindings.py`](../tests/rust_bindings/ops/test_op_functions_rust_bindings.py)
checks, for the function of every op, that it gives what `run` gives at the same
settings and at the defaults, that its signature has the schema's settings and
defaults and no name twice, that its docstring describes each argument and says the
same of the run's own arguments as every other, and that a refusal names the keyword.
[`test_patch_surface_and_colour_model_ops_rust_bindings.py`](../tests/rust_bindings/ops/test_patch_surface_and_colour_model_ops_rust_bindings.py)
checks the three ops with no settings against the methods of `SfmrReconstruction`,
their words, refusals and cancel, and the drop without photographs.
[`test_fill_surface_gaps_op_rust_bindings.py`](../tests/rust_bindings/ops/test_fill_surface_gaps_op_rust_bindings.py)
checks Fill Surface Gaps against `sfmtool.bench.fill_surface_gaps` on the value with its
pending edits merged, a run that writes no fill-in, and the refusals,
[`test_build_patch_cover_op_rust_bindings.py`](../tests/rust_bindings/ops/test_build_patch_cover_op_rust_bindings.py)
Build Patch Cover against `sfmtool.bench.build_patch_cover` in the same way, and
[`test_calibrate_colour_model_op_rust_bindings.py`](../tests/rust_bindings/ops/test_calibrate_colour_model_op_rust_bindings.py)
Calibrate Colour Model against `SfmrReconstruction.calibrate_colour_model` in the same
way, as
[`test_calibrate_uncalibrated_images_op_rust_bindings.py`](../tests/rust_bindings/ops/test_calibrate_uncalibrated_images_op_rust_bindings.py)
does Calibrate Images Not Calibrated against `calibrate_uncalibrated_images`. The tests of Refine All Normals and Expand All
Track Views from Python are
[`test_refine_all_normals_rust_bindings.py`](../tests/rust_bindings/ops/test_refine_all_normals_rust_bindings.py)
and
[`test_expand_all_track_views_rust_bindings.py`](../tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py).
