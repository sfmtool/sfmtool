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

The ops are the bench's three normal steps (Grown Plane, Pairwise
Flow and Masked Plane Normal), which make up
the `track_normal` family, Refine All Normals, whose params choose one of
them, and Expand All Track Views, which adds to each point's track
observations in the images that see its patch. The normal ops are what the
MCP tools `refine_all_normals` and
`fit_bench_track_normal`, Python's `sfmtool.bench.refine_normals` and `sfm
xform --refine-normals` run, and Expand All Track Views is what the viewer's
`Expand All Track Views...`, the MCP tool `expand_all_track_views`, Python's
`sfmtool.bench.expand_track_views` and `sfm xform --expand-track-views` run
([The surfaces](#the-surfaces)). The
design in
[drafts/operations.md](drafts/operations.md) proposes deriving the rest of
each surface from the crate.

## Rust API

The crate is [`crates/sfmtool-ops`](../crates/sfmtool-ops/src/lib.rs). It
depends on `sfmtool-core`, `sfmtool-params` and `sfmtool-progress`, and
nothing in the workspace below it depends on it.

```rust
pub enum ObjectType { Reconstruction, Track }
impl ObjectType { pub fn name(self) -> &'static str; } // "reconstruction", "track"

pub trait Object: Any + Send + Sync { const TYPE: ObjectType; }
// EditedReconstruction is a Reconstruction, EditableTrack a Track.

#[derive(Clone)]
pub struct ObjectValue { /* object type, Arc<dyn Any + Send + Sync> */ }
impl ObjectValue {
    pub fn new<T: Object>(object: T) -> Self;
    pub fn from_arc<T: Object>(object: Arc<T>) -> Self;
    pub fn object_type(&self) -> ObjectType;
    pub fn get<T: Object>(&self) -> Option<&T>;
    pub fn get_arc<T: Object>(&self) -> Option<Arc<T>>;
}

pub struct Port {
    pub name: &'static str,
    pub object_type: ObjectType,
    pub doc: &'static str,
    pub role: Option<PortRole>, // None on an input
}
pub enum PortRole { Replaces(&'static str), New }

pub trait Ports: Sized {
    const PORTS: &'static [Port];
    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError>;
    fn into_objects(self) -> Vec<ObjectValue>;
}

pub struct OpMeta {
    pub title: &'static str,
    pub doc: &'static str,
    pub good_for: &'static str,
}
pub struct OpContext<'a> {
    pub images: &'a [ProjectedImage<'a>], // one per image of the reconstruction
    pub pool: &'a RegionPool,
}

pub trait Op: Send + Sync + 'static {
    const ID: &'static str;
    type Params: Params;
    type Inputs: Ports;
    type Outputs: Ports;
    type Values: Values;
    fn meta() -> OpMeta;
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError>;
    fn run(inputs: Self::Inputs, params: &Self::Params, ctx: &OpContext<'_>,
        progress: &Progress<'_>) -> Result<(Self::Outputs, Self::Values), OpError>;
}

pub trait DynOp: Send + Sync { // implemented for every Op
    fn id(&self) -> &'static str;
    fn meta(&self) -> OpMeta;
    fn params_schema(&self) -> Schema;
    fn values_schema(&self) -> Schema;
    fn inputs(&self) -> &'static [Port];
    fn outputs(&self) -> &'static [Port];
    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError>;
    fn run(&self, inputs: &[ObjectValue], params: &Value, ctx: &OpContext<'_>,
        progress: &Progress<'_>) -> Result<DynRun, OpError>;
}
pub struct DynRun { pub outputs: Vec<ObjectValue>, pub values: Value }

#[non_exhaustive]
pub enum OpError {
    Params(ParamsError),
    PortCount { expected: usize, got: usize },
    WrongObjectType { port: &'static str, expected: ObjectType, got: ObjectType },
    NoSuchPoint { path: ParamPath, port: &'static str, point: u32 },
    Normal(NormalError),
    RefineNormals(RefineNormalsError),
    NoViewSource { path: ParamPath },
    ExpandTrackViews(ExpandTrackViewsError),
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
pub struct TrackNormalMember { pub op: &'static dyn DynOp, /* build */ }
impl TrackNormalMember {
    pub const fn of<T: Op>(op: &'static T) -> Self where T::Params: TrackNormal;
    pub fn build(&self, params: &Value) -> Result<Box<dyn TrackNormal>, ParamsError>;
}

// The ops: unit structs.
pub struct GrownPlaneNormal;      // grown_plane_normal
pub struct PairwiseFlowNormal;    // pairwise_flow_normal
pub struct MaskedPlaneNormal;     // masked_plane_normal
pub struct RefineAllNormals;      // refine_all_normals
pub struct ExpandAllTrackViews;   // expand_all_track_views

pub struct TrackInputs { pub track: Arc<EditableTrack>, pub reconstruction: Arc<EditedReconstruction> }
pub struct TrackOutputs { pub track: Arc<EditableTrack> } // Replaces("track")
pub struct ReconstructionPorts { pub reconstruction: Arc<EditedReconstruction> }
pub struct RefinedReconstruction { pub reconstruction: Arc<EditedReconstruction> } // Replaces("reconstruction")

#[derive(Params)]
pub struct RefineAllNormalsOptions {
    pub normal: OpChoice<TrackNormalFamily>,
    #[param(advanced)]
    pub point_indexes: Option<Vec<u32>>,
}

pub struct ExpandTrackViewsInputs { pub reconstruction: Arc<EditedReconstruction> }
pub struct ExpandTrackViewsOutputs { pub reconstruction: Arc<EditedReconstruction> } // Replaces("reconstruction")
impl ExpandAllTrackViews {
    // The part of the check that reads the params alone.
    pub fn check_params(params: &ExpandTrackViewsOptions) -> Result<(), OpError>;
}
// Expand All Track Views' params are core's ExpandTrackViewsOptions:
#[derive(Params)]
pub struct ExpandTrackViewsOptions {
    pub geometry: GeometryViewSourceOptions,
}
#[derive(Params)]
pub struct GeometryViewSourceOptions {
    pub enabled: bool, // true by default
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc: f64, // 0.7 by default
}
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
- **Ports are declared statically.** `Ports::PORTS` is a constant slice, so a
  surface lists an op's ports without running it, and `PortRole` says what an
  output is: `Replaces(input)` for the next version of that input, which the
  viewer would push as a version of the input's node, and `New` for a new
  object. A report is not a port; it is the op's values.
- **`ObjectType` is closed.** Every object type lives in this workspace, so
  a surface matches on it exhaustively and a new type shows every place that
  has to handle it. An `ObjectValue` holds its object behind an `Arc<dyn Any>`
  and its type beside it; the `Object` trait ties each Rust type to its
  object type, so `ObjectValue::new` cannot mislabel one.
- **The photographs and the region pool come in `OpContext`.** The normal
  steps borrow each image's camera, pose and decoded photograph as a
  `ProjectedImage<'_>`, which an `Arc<dyn Any>` cannot hold, so the images
  are not a port: the caller decodes them and passes them with the run.
  The draft proposes an `ImageSet` port in their place.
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
use sfmtool_ops::{registry, ObjectValue, OpContext};
use sfmtool_params::serde_json::json;
use sfmtool_progress::Progress;

let ctx = OpContext { images: &views, pool: &pool };
let refine = registry::op("refine_all_normals").expect("registered");
let run = refine.run(
    &[ObjectValue::new(edited)],
    &json!({ "normal": { "op": "grown_plane_normal", "params": { "resolution": 32 } } }),
    &ctx,
    &Progress::none(),
)?;
let next = run.outputs[0].get::<EditedReconstruction>().expect("a reconstruction");
println!("{}", run.values["points"][0]["outcome"]["kind"]);
```

## The ops

**The normal steps.** Each of the three reads a track and the reconstruction
the track was put on the bench from, and writes the turned track, which
replaces its input track. Its params are the step's own options struct
(`GrownPlaneNormalOptions` and the others, which derive `Params` in core), and
its values are the step's `NormalReport`, which derives `Values`. Its check is
the steps' shared precondition on the track (`normal_preconditions`: a track
at the track stage with a finite patch frame and two `in` observations) and
the step's own check of its options; its run calls the core step function.
The masked-plane normal's `warm_start` is no param, so through `DynOp` it is
always `None`; a typed caller that sets it gives the step its state.

**Refine All Normals.** It reads a reconstruction and writes the next version
of it. Its params are `normal`, an op choice of the `track_normal` family
whose default is the masked-plane normal at its defaults, as
`RefineNormalsOptions::default()` is, and `point_indexes`, the points to
refine, `None` for every finite point. Its check builds the chosen member and
runs the member's check, and refuses a `point_indexes` entry that names no
live point of the input: one deleted or replaced, or past the last. Its run
makes the same check of `point_indexes`, materialises a reconstruction with
pending point edits, runs `refine_normals_by` with the member, and writes a
reconstruction with no edits. Its values are core's `RefineNormalsReport`.

The input's points and the output's are numbered separately. `point_indexes`
are indexes into the input as it is given, pending edits included, and the
run maps them to the materialised rows with the `RowMap` that
`EditedReconstruction::materialize` returns. The report's per-point `index`
is the index in the output. The two agree for an input with no pending edits;
otherwise a deletion moves the later points down, a replacement takes the row
of the point it replaced, and an added point follows the base's. The op
returns the output reconstruction and the report, and not the map between the
two numberings; the draft proposes that the output carry it.

**Expand All Track Views.** It reads a reconstruction and writes the next
version of it, in which each point's track also observes the images that see
the point's patch and that the track's thresholds take in: for every point,
the bench's Geometry Search, the evaluation that follows it and Commit, with
every observation the point has kept
([core/bench/expand-track-views.md](core/bench/expand-track-views.md)). No
observation is removed or moved, and every point keeps its index. Its params
are core's `ExpandTrackViewsOptions`, one group of settings per source of
views, each with a switch `enabled` and the source's own settings beside it.
The one source is `geometry`, on by default, with `min_relative_zncc`,
Geometry Search's bar at its default of 0.7. Its check refuses params whose
every source is off with `OpError::NoViewSource`, which names
`geometry.enabled`; a bar outside `0 ..= 1` is refused by the params schema
when the params are read from JSON, and by the check as
`OpError::ExpandTrackViews` for a typed caller. The check reads nothing of
the reconstruction, and `ExpandAllTrackViews::check_params` is the same check
without one, for a surface that refuses its settings before it has loaded a
reconstruction, as a command line does. Its run makes the same check,
materialises a reconstruction with pending point edits, runs
`expand_track_views`, and writes a reconstruction with no edits. Its values
are core's `ExpandTrackViewsReport`: one status per point of the output, with
how many candidate observations the sources admitted, how many were added and
in which images, or why the point was skipped; and the totals over the points,
with the count of points skipped for each reason. It takes no `point_indexes`,
so the report's `index` is the only point numbering it has, the output's.

## The surfaces

Three surfaces take a value of the `track_normal` op choice from their caller,
build the configured step with `TrackNormalFamily::build` and run it through
`TrackNormal`. The names, types, defaults and ranges of its settings, and the
refusals, come from the family, so a setting added to a step's options struct
is a setting on each of them:

| Surface | How the choice is given | An example |
|---|---|---|
| MCP: `refine_all_normals`, `fit_bench_track_normal` | the argument `normal`, a JSON object ([gui/mcp-server.md](gui/mcp-server.md)) | `{ "op": "grown_plane_normal", "params": { "resolution": 32 } }` |
| Python: `sfmtool.bench.refine_normals` | the argument `normal`, a dict or an op id ([core/bench/refine-normals.md](core/bench/refine-normals.md)) | `normal="grown_plane_normal"` |
| `sfm xform --refine-normals` | the text form ([params.md](params.md#the-text-form)) | `grown_plane_normal,resolution=32` |

None of the three lists every setting up front: each lists the ops with what
they are good for, and gives one op's settings on request, through
`get_choice_settings`, `normal_op_help` and `--op-help`. MCP's reply gives one
level of an op's settings and lists the groups in it, which further calls open;
the other two print every setting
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
([`normal_step.rs`](../crates/sfm-explorer/src/normal_step.rs)). `NormalStep`
also passes the masked-plane normal its `warm_start`, which is no param. The
three step functions of `sfmtool.bench`, such as `grown_plane_normal`, call core
and take each setting as a keyword.

**Expand All Track Views** is on four surfaces, each of which reads the op's
params, checks them with `ExpandAllTrackViews::check_params` and runs the op
through `Op`. The names, types, defaults and ranges of the settings, and the
refusals, are the op's, so a second source of views added to
`ExpandTrackViewsOptions` is a group of settings on each:

| Surface | How the params are given | An example |
|---|---|---|
| Python: `sfmtool.bench.expand_track_views` | the argument `params`, a dict ([core/bench/expand-track-views.md](core/bench/expand-track-views.md#python-binding)) | `params={"geometry": {"min_relative_zncc": 0.5}}` |
| `sfm xform --expand-track-views` | the text form ([cli/reconstruction/xform/expand-track-views-command.md](cli/reconstruction/xform/expand-track-views-command.md)) | `geometry.min_relative_zncc=0.5` |
| The viewer: `Expand All Track Views...` on a reconstruction row's menu | a dialog, the property sheet of the params ([gui/edits/expand-all-track-views.md](gui/edits/expand-all-track-views.md) § "The settings dialog") | the *Geometry* section's *Min relative zncc* set to 0.5 |
| MCP: `expand_all_track_views` | the params' keys as arguments beside `reconstruction_label`, each with the params' own JSON Schema ([gui/mcp-server.md](gui/mcp-server.md)) | `{ "reconstruction_label": "seoul_bull", "geometry": { "min_relative_zncc": 0.5 } }` |

Python's report is the op's values as `Values::to_value` writes them, read
into a dict, and a refused setting is a `ValueError` that names it by its
path, under `params` in Python and as the key on the command line.
`expand_track_views_help` and `sfm xform --op-help expand_all_track_views`
print the op's title and doc and every setting.

The viewer runs the op as a background task, `Operation::EXPAND_ALL_TRACK_VIEWS`,
whose job decodes the photographs, folds the node's pending point edits in
and then calls `ExpandAllTrackViews::run` with them as the op's `OpContext`.
The dialog and the tool hold no name of a setting: the dialog draws the sheet
of `ExpandTrackViewsOptions::schema()` and the tool advertises and parses by
the same schema. The viewer's Action Log sentence, which is also the tool's
`report`, is written from the op's values in the viewer; the tool's reply
does not carry the values as an object.

## Testing

[`tests/normal_text_form.rs`](../crates/sfmtool-ops/tests/normal_text_form.rs)
reads the text form to the configured steps: an op with no settings is its
options struct's default, a setting reaches the step, and an unknown key is
refused; and the old method names are refused with the members listed. The text
form itself, over every field type, is tested in `sfmtool-params`
([params.md](params.md#testing)).
[`tests/normal_setting_limits.rs`](../crates/sfmtool-ops/tests/normal_setting_limits.rs)
goes through every numeric setting the three schemas list: each integer has a
limit, a value past a limit is refused at its key, and each setting runs at its
largest value on a short track.
[`tests/normal_working_memory.rs`](../crates/sfmtool-ops/tests/normal_working_memory.rs)
counts what each step holds on a track of 11 observations and checks it against
the bound a run over many points keeps to
([refine-normals.md](core/bench/refine-normals.md#memory)).
[`tests/normal_ops.rs`](../crates/sfmtool-ops/tests/normal_ops.rs) runs on the
seoul_bull ground truth and its checked-in photographs, loaded once, with the
first point that has eight observations evaluated on the bench. It checks that
the registry lists every op and the family's members in order, with consistent
ports and params schemas; that every member, and every variant with settings
inside the bench's `FitOptions`, says what it is good for; that each normal op through
`DynOp` gives the same track and values as its core step called directly, the
estimate of the expected kind, and values that fit its values schema; that a
swapped or missing object and a bad, unknown or out-of-range param are refused
by port or by path, on a normal op and on Refine All Normals; that Refine All
Normals' op choice lists the three members with their schemas and defaults to
the masked plane; that Refine All Normals through the typed op and through
`DynOp` gives, for three points, the report and normals of `refine_normals` with
each step; that on an input with deleted, replaced and added points it refines
the points at the asked indexes of the input, found again in the output by
position, and reports them by the output's indexes; that its check and its run
refuse a deleted, a replaced and an out-of-range index; and that the reports'
schemas state no default and no range and write `null` for a measurement the run
did not make.
[`tests/expand_ops.rs`](../crates/sfmtool-ops/tests/expand_ops.rs) runs Expand
All Track Views on the seoul_bull ground truth with one observation taken out
of each of three points' tracks. It checks that the op's params schema has the
`geometry` group with its switch on and its bar at Geometry Search's default;
that the check, the check of the params alone and the run refuse the switch
turned off, naming `geometry.enabled`, and a bar out of range by its path; that the typed op and
`DynOp` give the reconstruction and the report of `expand_track_views`, with
values that fit the values schema and totals that are the sums of the
per-point statuses; that each observation the report says was added is in
the output and was not in the input; that at least one of the three points
gains back the observation taken out of it; that no point loses or moves
an observation it had; and that an input with a point deletion not yet merged
is materialised first, the output holding the other points with the same
tracks and no edit.
