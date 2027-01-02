# Operations: one definition per primitive, on every surface

**Status:** Draft. New; would change
[gui/edits/README.md](../gui/edits/README.md),
[gui/mcp-server.md](../gui/mcp-server.md),
[gui/background-tasks.md](../gui/background-tasks.md),
[gui/document-model.md](../gui/document-model.md),
[gui/edit-history.md](../gui/edit-history.md),
[python-bindings.md](../python-bindings.md) and
the `xform` step specs such as
[cli/reconstruction/xform/refine-normals-command.md](../cli/reconstruction/xform/refine-normals-command.md).
Built so far: the `sfmtool-params` crate and its `Params` derive, with the
field types from bool to tagged variant and the property sheet model,
described in the standing spec [params.md](../params.md), and the derive on the
normal steps' settings structs, on the bench's `FitOptions` and on the optical
flow's `DisFlowParams` in core; the `Values` derive on the normal steps'
reports and Refine All Normals' report, and the op choice field type, also in
[params.md](../params.md); and the crate `sfmtool-ops`, described in the
standing spec [ops.md](../ops.md), with `ObjectType`, ports and their roles,
the `Op` trait and `DynOp`, the registry, the `TrackNormal` family of the
normal ops, Refine All Normals as an op whose params choose a member, and
beside it Expand All Track Views, an op that adds to each point's track
observations in the images that see its patch, on four surfaces,
`sfmtool.ops.run`, `sfm xform --expand-track-views`, the viewer's `Expand All
Track Views...`, a background task behind a dialog that is the property sheet of
the params, and the MCP tool `expand_all_track_views`, whose schema and parse
are the params'; and Prune Covered Observations; the three that edit a
reconstruction, Refine All Normals with them, on every surface through code
that names no op: `sfmtool.ops.run`, which runs an op by its id, `sfm xform`'s
`OpTransform`, the viewer's
`AppState::start_op`, and MCP's one command for an op, with a tool that reads what
a run reported of each point; and
the general shape of what a run returns on each output port, `Replaced<T>` and
`OutputValue`; and the facts the viewer's background queues need of an op, in the
op's own declaration, with one description of a task made from it or from a
`background::Operation` constant not converted yet; and
Convert to Patch Surfaces, Drop Patch Surfaces and Drop Colour Model, three edits
with no settings, and Fill Surface Gaps, Build Patch Cover,
Calibrate Colour Model and Calibrate Images Not Calibrated, which have some, from `sfmtool.ops.run`, the
viewer and MCP by the same code; and
what one run path needs of any op: checks that
refuse all that a run refuses without reading a file, the workspace's cache that a
run reads files through, the point map and "unchanged" in the output, one
cancelled error, and
the texts; and the normal family on three surfaces, whose settings and
refusals come from the family's schema: the MCP tools `refine_all_normals`
and `fit_bench_track_normal`, `sfmtool.ops.run` and `sfm xform
--refine-normals`; and the egui renderer of the property sheet, described in the
standing spec [gui/property-sheet.md](../gui/property-sheet.md), in the dialog
of the normal steps' settings that the viewer opens over a reconstruction, from
Refine All Normals, and over one bench track, from Track View, and in the one
settings dialog that any op `start_op` runs has. Nothing else in it
is built. Decided by the
maintainer: an
**operation** (an *op*) is defined once, in Rust, and every surface (Rust
callers, the viewer's MCP endpoint, Python and `sfm xform`, and the viewer)
is derived from that definition; an op's settings are described by a small
crate low in the dependency graph, `sfmtool-params`, which also holds a
**property sheet** model independent of egui; settings (*params*) are kept
apart from the objects an op reads and writes (*ports*); an op family with an
**op choice** parameter replaces closed enums such as `RefineNormalsStep`;
ops can be assembled into **pipelines** stored as data; the work goes one op
at a time, starting with the normal steps and Refine All Normals; and
*params* is the name for the parameters provided to an op, beside the
glossary's `*Options` suffix for settings structs; and the viewer's
`background::Operation` is replaced by `Op`, so every task its background
queues run is an op, which also settles the word *operation*, since no
second type of that name is left; and an op outputs **values**, named and
typed measurements of its run described in the same schema language as its
params, from which the sentence a person reads is built. Also decided: an
op says where each figure it used came from, read in its run or taken from
its input's stored state; a pipeline step records every param's value and
source; a value that a run can leave null binds to a required field only
with a fallback, and is otherwise refused before the run; and a value the
earlier step did not produce although its schema says it always does is an
error before the step that binds it runs. Decided by the maintainer as well:
an op's id is its one name on every surface, so the old method names
(`masked_plane` and the others) went at once, with no alias; one MCP tool
takes an op choice as a parameter, rather than one tool per member; and the
command line can set every param of an op, in the text form
[params.md](../params.md#the-text-form) describes, rather than leaving
settings to a pipeline file. The maintainer decided too that an op's outputs
are ports as its inputs are, so that one run can return several objects of
different types, such as a mesh and a reconstruction
([What a run returns](#what-a-run-returns)), and that one run is one undo step
([One run is one undo step](#one-run-is-one-undo-step)), and that an op on a whole
reconstruction always returns one with no pending edits, even where it changed
nothing ([Settled choices](#settled-choices)). The maintainer decided
one name too:
**field type** names what the schema says a param or value field holds,
and the **field type system** is the set of field types and the rules that
check a value against its field. Following from that name rather than
decided apart from it, the draft calls the enum of objects a port holds
`ObjectType`, not `ObjectKind`, so that fields and ports use one word. Which
field types there are, beyond that name, is proposed, not decided. How an op
knows that object
state derived from a measurement, such as the stored colour test, no longer
describes its input is open, and so is how the command line spells a
binding. Several names and details,
listed under [Open questions](#open-questions), are not decided.

## Purpose

A primitive such as "turn every point's patch to its masked-plane normal" is
written once in `sfmtool-core` and then written again, by hand, for each place
a person or a program can ask for it: a Python binding, an `sfm xform` flag, a
viewer menu entry, a background job, an MCP tool with its JSON schema, and an
Action Log line. Each copy chooses its own subset of the settings, its own
refusals and its own summary sentence, and the copies drift. This draft
proposes that each primitive becomes an **op**: one Rust type that states its
settings, its inputs and outputs, its preconditions and what it produces, and
from which every surface takes what it needs. A reader who has seen only the
`sfm` command line can think of an op as one `sfm xform` step that the viewer,
MCP and Python also see, with the same settings and the same name.

## What one operation costs today

Refine All Normals is the worked example. It turns the patch of every finite
point to the normal one of the bench's normal steps finds
([core/bench/refine-normals.md](../core/bench/refine-normals.md),
[gui/edits/refine-all-normals.md](../gui/edits/refine-all-normals.md)). It is
stated in the places below, as they stood before any surface was derived. The
rows of the Python binding, the `sfm xform` step and flags, the MCP catalog
and the MCP parse no longer restate the settings: they take them from the
`track_normal` family's schema ([ops.md](../ops.md#the-surfaces)), and the
viewer's enum is replaced by `NormalStep`, an op's id with its params. The
viewer's edit, the MCP command with its dispatch, and their log arms are replaced
by the run path of every op ([ops.md](../ops.md#the-surfaces)). The rest
of each row still stands
([Evaluation of the first op family](#evaluation-of-the-first-op-family)).

| Layer | Where | What it restates |
|-------|-------|------------------|
| Core | [`bench/refine_normals.rs`](../../crates/sfmtool-core/src/bench/refine_normals.rs) | `RefineNormalsOptions { step, point_indexes }`, the closed enum `RefineNormalsStep { GrownPlane, MaskedPlane }` with its `fit()` and `check()`, `refine_normals(recon, images, pool, options, progress)`, and the summary sentence it reports as progress |
| Python binding | `sfmtool-py/src/bench/refine_normals.rs`, since removed | `method` as a string (`"masked_plane"`, `"grown_plane"`, exported as `REFINE_NORMALS_METHODS`), about sixty keyword settings flattened from the steps' options structs, and the refusal of a keyword the chosen step does not take |
| `sfm xform` step | `xform/_refine_normals.py`, since removed | `RefineNormalsTransform(method, colour_reading)`, its `required_feature_source = "embedded_patches"` and `reads_photographs = True` attributes, its own patch-frame refusal, and `_summary`, a third summary sentence |
| `sfm xform` flags | [`xform/_arg_parser.py`](../../src/sfmtool/xform/_arg_parser.py) | `--refine-normals method=NAME,colour_reading=on`, the keys `_REFINE_NORMALS_KEYS` lists, and their refusals |
| `sfm xform` runner | [`xform/_apply.py`](../../src/sfmtool/xform/_apply.py) | `apply_transforms` reads the two attributes above: it checks `required_feature_source` against the current value before each step, and passes one shared workspace cache to every step that runs an op, and its photograph cache to every other step with `reads_photographs` |
| Viewer operation | [`background/mod.rs`](../../crates/sfm-explorer/src/background/mod.rs) | `Operation::REFINE_ALL_NORMALS`, since removed: its name, cancellable, kind, queue and lock |
| Viewer edit | `state/edits/refine_all_normals.rs`, since removed | a viewer enum `RefineAllNormalsStep` mapped onto core's, `refine_refusal`, `start_refine_all_normals`, `refine_all_normals_job` (decode the photographs, materialise the overlay, run, build the `PointMap` chain); the version label and the Action Log's sentence are the op's (`Op::text`) |
| MCP catalog | [`mcp/tools/catalog/edit.rs`](../../crates/sfm-explorer/src/mcp/tools/catalog/edit.rs) | the `refine_all_normals` entry: a hand-written description and JSON schema with `reconstruction_label` and `method`, and its examples |
| MCP parse | [`mcp/tools.rs`](../../crates/sfm-explorer/src/mcp/tools.rs) | `"refine_all_normals" => Command::RefineAllNormals { .. }` and `refine_all_normals_step`, which maps `method` onto the viewer enum |
| MCP dispatch | [`mcp/mod.rs`](../../crates/sfm-explorer/src/mcp/mod.rs), [`mcp/edit.rs`](../../crates/sfm-explorer/src/mcp/edit.rs) | the `Command::RefineAllNormals` variant, its dispatch arm, and `edit::refine_all_normals`, which resolves the label and answers with a version or a background handle |
| MCP log | [`mcp/logged.rs`](../../crates/sfm-explorer/src/mcp/logged.rs) | three `match` arms: the wire name, the label the call targets, and the Action Log kind |
| Scene tree | [`scene_graph/menus.rs`](../../crates/sfm-explorer/src/scene_graph/menus.rs) | `show_refine_normals_entry`: the greyed entry with the refusal as its hover text, or a submenu of the steps with a hover sentence for each |

Each surface exposed a different part of the settings:

- **Core** took the whole of each step's options struct and `point_indexes`.
- **The Python binding** took `method`, `point_indexes`, `colour_reading` and
  the Grown Plane options flattened into one keyword list; the masked fit
  itself ran at its defaults.
- **`sfm xform`** took `method` and `colour_reading` and nothing else.
- **MCP** took `method` only.
- **The viewer** offered each step at its defaults, one submenu entry per step.

Core, Python, `sfm xform` and MCP now take every setting of each of the
normal ops.

So does the viewer, in one dialog that Refine All Normals and Track View both
open. Track View's buttons and the other submenu entries run the steps at their
defaults.

The same pattern repeats for every whole-reconstruction viewer edit. Thirteen
`AppState::*_job` methods in
[`state/edits`](../../crates/sfm-explorer/src/state/edits.rs) and its submodules build a background
edit's job, and each restates the target resolution, the refusal, the
materialisation of pending point edits, the `PointMap` chain, the version
label and the summary, and, where it reads photographs, their decode.

There is a precedent for a fix. `Progress`, in
[`sfmtool-progress`](../../crates/sfmtool-progress/src/lib.rs), is a small
crate with no dependency but `std`, used by the format crates, core, the
bindings and the viewer alike, so that phases, counts and cancellation are
written once and every layer reads them the same way. This draft proposes the
same for settings, and an op layer above core that uses it.

## `sfmtool-params`: describing settings

The crate and its derive are built, and [params.md](../params.md) describes
them: the `ParamField` and `Params` traits, the schema, the field types from
bool to tagged variant, the attributes, the errors, the JSON Schema output and
the property sheet model below. The derive is on the normal steps'
`*Options` structs, the bench's `FitOptions` and the optical flow's
`DisFlowParams` in core, with every settings type inside them; the derive on
core's other `*Options` structs and the other field types are not built yet.

`sfmtool-params` is a crate placed as low as `sfmtool-progress`: it depends on
`std` and `serde_json` and on no sfmtool crate, so the format crates, core and
everything above can use it. A companion proc-macro crate holds the derive.

The derive goes directly on core's existing `*Options` structs, so that a
setting's default and its doc comment have one home.

*Params* is the name for the parameters provided to an operation, decided by
the maintainer: the crate `sfmtool-params`, the `Params` derive and trait,
and `Op::Params`. This does not change the glossary's `*Options` and
`*Params` rows ([GLOSSARY.md](../GLOSSARY.md) § "Rust type names"), which
govern the suffix of a struct's name. A core settings struct keeps the
`*Options` suffix and derives `Params`, `Op::Params` is bound to such a
struct, and no new settings struct is named `*Params`. The glossary
row **params (of an operation)** ([GLOSSARY.md](../GLOSSARY.md) § "Settings
described by a schema") says this, and reads the `*Options` row's "not
`*Params`" as being about struct suffixes.

```rust
/// How the masked plane normal runs (abridged; the attributes are examples).
#[derive(Debug, Clone, Params)]
pub struct MaskedPlaneNormalOptions {
    /// The read square's half side, in patch half-extents. 3.
    #[param(range = 1.0..)]
    pub read_half_extents: f64,
    /// A cell's side, in samples, an even number. 8.
    #[param(range = 2..=24)]
    pub cell_side: u32,
    /// Samples along one side of the patch where the reconstruction stores no
    /// patch bitmaps. 24.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    // …
}
```

Field attributes include a range, a unit, a quantity, a log scale,
`advanced` (shown in the sheet's collapsed section), `allow_non_finite` (a
float that may be infinite or NaN), `rename` and `skip` (not a setting, such
as per-track state). A field whose Rust type is another settings struct is
shown as a group with no attribute, since the field's Rust type implements
`ParamField` as a struct. Each field has a **field type**, listed in
[Field types](#field-types).

The crate converts a settings value to and from a JSON value, a
`serde_json::Value`, so a surface that speaks JSON (MCP, a pipeline file,
Python dictionaries) needs no code per op, and checks a value against the
schema with messages that name the field.

It also holds the **property sheet model**: rows, groups, the advanced
section, show-if conditions (a row shown only when another field has a given
value) and validation messages, built from a schema and a value, with edits
applied back to the value. The model knows nothing of egui. The first renderer
is an egui one in `sfm-explorer`; another (a web page, a terminal) could read
the same model later. The model is built
([params.md § The property sheet model](../params.md#the-property-sheet-model)),
with a plain-text renderer that its tests read, and so is the egui renderer
([gui/property-sheet.md](../gui/property-sheet.md)).

### Field types

A **field type** is what the schema says a param or value field holds. It is not the field's Rust type: a field whose Rust type is
`[f64; 4]` can have field type `Rotation`, and two fields of one Rust type
can have different field types. This draft says "Rust type" wherever the
Rust type of a struct field is meant. The **field type system** is the set
of field types and the rules that check them: a value bound from an earlier
step fits a field only where its field type, unit, quantity and frame are
the field's, and a literal or a bound value is checked against the field's
range and form
([A bound value that is missing](#a-bound-value-that-is-missing)).

The field types are listed below. The first four items are built
([params.md § Field types](../params.md#field-types)); the rest are added to
the `#[non_exhaustive]` `FieldType` with the first op that needs each.

- bool, integer, float, string, enum;
- a struct, shown as a group;
- an optional value and a list;
- a **tagged variant**: an enum whose variants carry their own fields, written
  as `{ "kind": …, …fields }`;
- an **op choice**, an op from a family together with that op's own settings
  ([Op families and op choice](#op-families-and-op-choice));
- the **geometric** field types below;
- an **element reference** and its set form, a param that names an image, a
  camera or a point of an input
  ([Params that name an element](#params-that-name-an-element));
- a **path** ([Paths](#paths)).

#### Geometric field types

`sfmtool-params` keeps no dependency but `std` and `serde_json`, so it does
not use nalgebra. A geometric field type is stored as fixed-size float
arrays with a stated meaning, and core converts it to its nalgebra type where
it computes. Quaternions are WXYZ,
scalar first, as [formats/camrig-file-format.md § Coordinate and quaternion
conventions](../formats/camrig-file-format.md#coordinate-and-quaternion-conventions)
states for `.camrig` and `.sfmr`.

| Field type | Stored form | Core type | A use today |
|------------|-------------|-----------|-------------|
| `Point3` | `[x, y, z]` | `nalgebra::Point3<f64>` | none as a setting today |
| `Vector3` | `[x, y, z]` | `nalgebra::Vector3<f64>` | `sfm xform --translate X,Y,Z` (`TranslateTransform`) |
| `Direction3` | a unit `[x, y, z]`, normalised on input; a zero vector is refused | `nalgebra::Vector3<f64>` | the axis of `sfm xform --rotate`: `RotateTransform` normalises it, and `Se3Transform::from_axis_angle` refuses a zero axis |
| `Rotation` | a unit quaternion `[w, x, y, z]` | `RotQuaternion` | `sfm xform --rotate AXISX,AXISY,AXISZ,ANGLE`, the angle with a `deg` or `rad` suffix (`_parse_rotate` and `parse_angle` in [`xform/_arg_parser.py`](../../src/sfmtool/xform/_arg_parser.py)) |
| `Pose` | a rotation and a translation, `{ "rotation_wxyz": [w, x, y, z], "translation": [x, y, z] }` | `RigidTransform` | Move Camera: `move_camera(recon, image, world_from_camera)` in [`move_camera.rs`](../../crates/sfmtool-core/src/reconstruction/move_camera.rs) takes an `Se3Transform` and does not read its scale, and the wire's `move_camera_image` sends `world_from_camera` as `rotation_wxyz` and `translation`. As a `Pose` it carries no scale |
| `Similarity` | a rotation, a translation and a scale, `{ "rotation_wxyz", "translation", "scale" }`, applied as `p' = scale · (R · p) + t` | `Se3Transform`, which despite its name holds a scale ([`se3_transform.rs`](../../crates/sfmtool-core/src/geometry/se3_transform.rs)) | the wire's `set_reconstruction_transform`, whose `transform` is this stored form exactly; as a value, the fitted transform of alignment, `RobustSimilarity::transform` from `fit_robust_similarity` ([`robust_similarity.rs`](../../crates/sfmtool-core/src/analysis/alignment/robust_similarity.rs)); `--rotate`, `--translate` and `--scale` each build an `Se3Transform` today |
| `Matrix { rows, cols }` | `rows × cols` floats, row-major | `nalgebra::Matrix3<f64>` and the like | mostly values: `FundamentalEstimate::f_matrix`, `RayEssential::e_matrix` and `HomographyEstimate::h_matrix` in core's `geometry` module; none is an op's value today |
| `Point2` | `[x, y]` in pixels, origin at the image's top-left, `x` right, `y` down, the centre of the pixel in column `x` and row `y` at `(x + 0.5, y + 0.5)` ([formats/sfmr-file-format.md § Pixel space](../formats/sfmr-file-format.md#pixel-space)) | `[f64; 2]` | the `pixel` of Create Track at Pixel (`build_track_at_pixel`) and Find Nearby Tracks (`find_nearby_tracks`), in the image their `image` names |

**One stored form, several entry forms.** JSON, pipelines and Python always
carry the stored form, Python as a numpy array of the declared shape. Each
surface converts the entry forms it accepts into it: a `Rotation` can be
entered as an axis and an angle, as `--rotate` takes it, as a quaternion, or
as a 3×3 matrix, and the viewer shows Euler angles for entry and display only,
never storing them. Input is checked: a quaternion is normalised where its
norm is within a tolerance of 1 and refused otherwise, and a matrix entered as
a rotation is checked to be one. Today the wire's `move_camera_image`
normalises its `rotation_wxyz` on arrival whatever its length, so the
tolerance is a change there, and core's `move_camera` refuses a rotation whose norm
is more than `1e-6` from 1 (`MoveCameraError::InvalidPose`).

**Frame.** A geometric field type carries the coordinate frame it is in
(world, camera or image), as a field carries its unit. A `Pose` or a
`Similarity` names the two frames it maps between, as `world_from_camera`
does; the glossary's **`quaternion_wxyz`** and **`rotation_wxyz`** rows
([GLOSSARY.md](../GLOSSARY.md) § "Camera poses on the wire") keep a
world-to-camera rotation apart from a camera-to-world one by field name
today. A length in the world frame is in the reconstruction's
`world_space_unit`, or in **scene units** where the file names none
([GLOSSARY.md](../GLOSSARY.md), **world-space unit** / **scene units**). The
check before a run compares frames as it compares units and quantities, so a
camera-frame direction does not bind to a world-frame field.

#### Paths

`Path { role, entry, extensions }`, where `role` is `Input` (a file the op
reads), `Output` (a file it writes) or `Recorded` (a path it stores rather
than opens), `entry` is a file or a directory, and `extensions` lists the
extensions it takes. The uses:

- the paths of the files Open reads, `Input` files, which are its param
  ([Every constant as an op](#every-constant-as-an-op));
- `report` of `--fill-surface-gaps`, an `Output` file, `.json`. Today it is
  taken as written, as Python's `Path(report)`, so a relative path is against
  the process's working directory, and its parent directories are made
  ([`xform/_fill_surface_gaps.py`](../../src/sfmtool/xform/_fill_surface_gaps.py));
- `wspath` of `--minimal`, `Recorded`: it is written into the output's
  `workspace.relative_path` as given, relative to the output's directory, and
  never resolved
  ([cli/reconstruction/xform/xform-command.md](../cli/reconstruction/xform/xform-command.md)
  § "`--minimal wspath=<path>`").

A file that holds an object an op reads, such as the reference `.sfmr` of
`sfm xform --align-to PATH`, is an input port chosen by its path
([How each surface handles objects](#how-each-surface-handles-objects)), not
a `Path` param.

The viewer shows a file dialog for an `Input` or `Output` path. A pipeline
file resolves a relative `Input` or `Output` path against the workspace,
which is a change: `sfm xform` takes such paths against the working
directory today, and a flag given on the command line still does, being
resolved before it becomes a pipeline step. A `Recorded` path is never
resolved. What a pipeline file run outside any workspace takes a relative
path against is open ([Open questions](#open-questions)). The command line's
binding shorthand refuses an `@` binding on a field whose field type is
`Path`, so no path that works today stops working.

#### Pickers in the sheet model

The property sheet model can declare that a field is picked from somewhere,
without naming a widget: a point from the 3D view, an image from the Image
Browser, a rotation or a pose by a 3D gizmo, a file from a file dialog. The
egui renderer maps each to a widget. An element reference is shown as a
picker rather than a number box. Number boxes and pickers come first; gizmos
come later. The built model has no picker yet, since none of its field types
is picked; each picker is added with the field type that needs it.

#### Not field types

An array sized by the data, such as a weight per point or a mask per image,
is never a param. It is an input port, or a value keyed to an object's
elements ([Values keyed to an object's elements](#values-keyed-to-an-objects-elements)).

## Params and ports

An op has two sorts of argument, and they are kept apart.

- **Params** are settings: small values that can be written down, edited in a
  property sheet, serialised into a pipeline, and given defaults.
- **Ports** are the data the op reads and writes: a reconstruction, a track,
  a set of images. They are passed by reference and chosen (from the scene, by
  label, as a Python object, as an earlier step's output), never edited in a
  sheet.

An object's type is declared beside the ops, which know what each type
holds; as built, `ObjectType`, `Port` and `ObjectValue` are in `sfmtool-ops`
([ops.md](../ops.md)) rather than in `sfmtool-params`, since no settings
field names an object type yet. The sketch:

```rust
#[non_exhaustive]
pub enum ObjectType {
    Reconstruction,
    Track,
    ImageSet,
    TriangleMesh,
    CamRig,
    PatchFile,
    // …
}

pub struct Port {
    pub name: &'static str,
    pub object_type: ObjectType,
    pub doc: &'static str,
    pub arity: Arity,   // One, Optional or Many
    pub role: PortRole, // outputs only; see below
}

pub struct ObjectValue {
    pub object_type: ObjectType,
    pub payload: Arc<dyn Any + Send + Sync>,
}
```

`ObjectType` is a closed enum rather than a registry of strings because every
object type lives in this workspace, and a closed enum lets each surface match
on it exhaustively, so adding an object type shows every place that has to
handle it. A
derive over an op's `Inputs` and `Outputs` structs lists its ports. The op's
typed wrapper downcasts the payloads, so a Rust caller passes and receives
typed values and never sees `Any`.

There is no triangle mesh type in the workspace today, and this draft builds
none. `TriangleMesh` would be the first object type added through this design
rather than before it.

### Port roles

The viewer's edits assume that an edit takes the selected reconstruction and
returns its next version. An output port's **role** states what the output is,
so that a surface knows what to do with it:

- `Replaces(input)`: the output is the next version of the named input. The
  viewer pushes it as a version of that node, with its index maps.
- `New`: a new object. The viewer adds a scene node for it.

In the viewer a track has no node of its own. It is an item on the bench of a
reconstruction's node, and the bench is part of each version of that node
([gui/document-model.md](../gui/document-model.md)). So a track that replaces
its input is a version of that node with the track changed on its bench, and a
`New` track is put on that bench.

What a run found, as opposed to an object it made, is not a port: it is the
op's values ([Values](#values)).

### What a run returns

An op's outputs are named ports, as its inputs are, and an op can declare any
number of them, of different object types. One run could return a mesh and a
reconstruction. An input that no output replaces is only read, and stands as it
was after the run. At most one output replaces a given input, and an output has
the name of an input only where it replaces that input.

As built, `Outputs::PORTS` is a list, `DynRun::outputs` has one entry per port, in
the ports' order, and a test over the registry checks both rules. Every op so far
has one output, and none makes a new object.

What a run did on an output port is one of these:

- on a `Replaces` port, **unchanged**: the input stands as it was given, which for a
  reconstruction is an answer only where it had no pending edits;
- on a `Replaces` port, a **next** object, with an index map for each of its
  element types ([Index maps](#index-maps));
- on a `New` port, a **new** object, or as many as the port's arity allows,
  with no map, since it has no earlier version.

Each port has its own answer, so one run can leave a reconstruction unchanged
and make a mesh. The Rust shape is generic over the object type. Built, in
[`output.rs`](../../crates/sfmtool-ops/src/output.rs) and
[`object.rs`](../../crates/sfmtool-ops/src/object.rs)
([ops.md](../ops.md#rust-api)):

```rust
pub trait Object: Any + Send + Sync {
    const TYPE: ObjectType;
    type Maps: Into<IndexMaps>; // one field per element type with a map; () for none
}

/// What a run did on a `Replaces` port, in an op's typed `Outputs`.
pub enum Replaced<T: Object> {
    Unchanged,
    // only_merged: the object is the input with its pending edits merged.
    Next { object: Arc<T>, maps: T::Maps, only_merged: bool },
}

/// The maps of a reconstruction, its `Object::Maps`.
pub struct ReconstructionMaps { pub points: PointMap }

/// What a run did on any output port, as `DynOp` returns it.
pub enum OutputValue {
    Unchanged,
    Next { object: ObjectValue, maps: IndexMaps, only_merged: bool },
    New(Vec<ObjectValue>), // as many as the port's arity allows
}

impl IndexMaps { pub fn points(&self) -> Option<&PointMap>; }
```

A typed `Outputs` struct has a `Replaced<T>` field for each `Replaces` port. An op
whose one output is a reconstruction has `Replaced<EditedReconstruction>` itself as
its `Outputs`. Still proposed, for the first op that needs them:

- for each `New` port a field `Arc<T>`, `Option<Arc<T>>` or `Vec<Arc<T>>`, by the
  port's arity, which a `Port` does not state yet;
- the maps of a reconstruction's images and cameras as further fields of
  `ReconstructionMaps`, and one of a track's observations, whose `Maps` is `()`;
- `IndexMaps::get(ElementType) -> Option<&IndexMap>` in place of
  `IndexMaps::points`, with the enum `ElementType` of [Index maps](#index-maps).

The form is generic, rather than an enum written for each object type, because the
cases do not depend on the object type and only the maps do. An enum per type
would repeat the cases, and could leave one out. A surface that has to
treat each object type apart still matches exhaustively, on the closed
`ObjectType` of the `ObjectValue`. `Maps` is a struct per object type, so an op
that leaves out a map does not compile. The maintainer has not decided the names.

### Params that name an element

A param can name an element of an object on one of the op's input ports: an
image, a camera or a point of a reconstruction, or a face of a mesh. Its field
type is `ElementRef { port, element }`, where `element` is an element type of
the port's object type ([Index maps](#index-maps)), and a set of them is
`ElementSet { port, element }`. The uses today are Move Camera's `image:
usize` (`move_camera`), the `image: u32` of Create Track at Pixel and Find
Nearby Tracks, and, in set form, `RefineNormalsOptions::point_indexes:
Option<Vec<u32>>`.

- **Across versions**: it follows the index maps of its element type from
  version to version, as the selection of a point does
  ([Every object type is an edited object](#every-object-type-is-an-edited-object)).
- **Checked**: it is checked in range against the object actually on the
  port, as core checks it today (`MoveCameraError::ImageOutOfRange`, and
  `refine_normals` refusing a point index the value does not hold).
- **By name**: MCP and Python may accept a name that resolves to the index,
  such as an image's name. The wire's `camera_image` already takes an index
  or a name (`CameraImageSel` in
  [`mcp/mod.rs`](../../crates/sfm-explorer/src/mcp/mod.rs)).
- **In the viewer**: a picker rather than a number box
  ([Pickers in the sheet model](#pickers-in-the-sheet-model)).

A per-element value bound as a selection ([Pipelines](#pipelines)) gives an
`ElementSet`: the points whose per-point value is above a bound fill a
`point_indexes` field. The check before the run confirms that the value is
keyed by the elements the field names, points by points, and that it
belongs to the object on the field's port; where the value was keyed at an
earlier version, the runner follows it through the index maps between.

## How each surface handles objects

Each surface implements one trait whose methods match on `ObjectType`:

| Hook | Viewer | MCP | Python | Pipeline runner |
|------|--------|-----|--------|-----------------|
| choose an input | a scene picker, defaulting to the selection | a label argument | the Python object passed | a file path, or an earlier step's output |
| take each output | push a version, or add a node | reply with a handle and a summary | return the object under its port's name | bind it to a later step, or write it |
| describe | the tree row and its tooltip | a JSON summary | `__repr__` | a log line |

These implementations live in crates that already depend on core (the viewer,
the bindings, the runner), so every dependency still points downward.

### Several outputs on each surface

Each surface would take the outputs of a run port by port. Today the run paths
that name no op take one reconstruction and give back one: `sfmtool.ops.run` and
the viewer's `start_op` refuse an op for which `edits_one_reconstruction` is
false, and such an op has no function in `sfmtool.ops`
([`reconstruction.rs`](../../crates/sfmtool-ops/src/reconstruction.rs)).

- **The viewer** would install all the outputs of a run on one frame, or none of
  them where the run failed or was cancelled. Outputs that belong to one node,
  such as a reconstruction and a track on its bench, are one version of it. A
  `Replaces` output that is unchanged also makes a version, which shares the
  document of the version before it, as an unchanged run does now
  ([ops.md](../ops.md#the-surfaces)). The run has one Action Log row. A run that
  would replace one object through two of its ports is refused before it starts.
- **Python** would return the outputs by port name. Today `sfmtool.ops.run` and
  each op function return an `OpRun`
  ([`ops.rs`](../../crates/sfmtool-py/src/ops.rs)), whose `reconstruction`,
  `changed` and `map` are those of the one output, beside `values`, `outcome`
  and `label(name)`. The general form is `done.outputs["mesh"]`, an object that
  has `object`, and for a `Replaces` port `changed` and `maps`, one map per
  element type. `values`, `outcome` and `label` belong to the run and stay where
  they are. Adding `outputs` breaks no script. Removing `reconstruction`,
  `changed` and `map` from the `OpRun`, or keeping them for an op whose one
  output is a reconstruction, is to be decided when the first op with other
  outputs reaches Python, and so is how `run` takes inputs other than one
  `reconstruction`.
- **`sfm xform`** writes one file, the reconstruction at the end of the chain:
  `OpTransform.apply` ([`xform/_op.py`](../../src/sfmtool/xform/_op.py)) returns
  one reconstruction, which `apply_transforms` hands to the next step. Every
  other output would need a destination given on the command line, a file to
  write, as `report=PATH` of `--fill-surface-gaps` gives one for a report. An
  output with no destination is refused before the run, by its port's name,
  rather than dropped after it. How the destination is spelled is open
  ([Open questions](#open-questions)).
- **MCP** would list the outputs in the reply, one entry per port: the port's
  name, the object type, a handle (the node's label and the version's serial),
  whether it changed for a `Replaces` port, and a summary such as the counts of
  its elements. Today the reply has the version, `changed`, the sentence and the
  values ([gui/mcp-server.md](../gui/mcp-server.md)). `get_op_values`, which
  takes `points`, would take the port and the element type as well.
- **A pipeline** binds an input of a later step to an output by the step and the
  port's name ([Binding an input to an output](#binding-an-input-to-an-output)).

### One run is one undo step

In the viewer a run is one step of the history whatever it returns: a run that
pushes a version on one node and adds another node is taken back whole by one
Undo, and put back whole by one Redo.

The history cannot do this today. It is per node: each `SceneNode` holds a
`History` with its own versions and cursor
([`document.rs`](../../crates/sfm-explorer/src/document.rs)), `AppState::undo`
moves the cursor of one node, and the Edit menu acts on the selected node
([gui/edit-history.md](../gui/edit-history.md)). An edit of several nodes in one
version is a non-goal of [gui/document-model.md](../gui/document-model.md).
Adding a node (`AppState::append_node`) is recorded in no history, so Undo does
not take back an Open, and closing a node drops its history with it. The rule
holds today for a run whose outputs all belong to one node: Find Nearby Tracks
puts tracks on the bench and commits points as one version
(`History::push_pair`). Create Track at Pixel is the exception, with a version
for the track and another for its commit ([Open questions](#open-questions)).
Three ways to extend the rule to several nodes:

- **(a) Per-node histories, with runs that span them.** Each version records the
  run that made it, and a node that a run added records that run. Undo on any of
  these nodes moves all of them, and takes the added nodes out of the scene with
  their histories kept, so that Redo puts them back. It needs a rule for a node
  of the run that has been edited since: Undo refuses and names the node, or
  takes back only the version it was asked for.
- **(b) One history for the scene.** One cursor walks the steps of every node,
  adding and closing a node included. A run is then one step with no further
  rule, but an Undo meant for one node would take back a later edit of another,
  which is the reason [gui/edit-history.md](../gui/edit-history.md) gives for
  keeping the history per node.
- **(c) Per-node histories as they are.** Undo takes back the version on the
  node it acts on, and an added node is closed by hand. This changes nothing and
  does not meet the rule.

The draft leans to (a), with the refusal, since it keeps the independence of the
nodes and changes only what a run of several nodes does. It is not decided. Two
questions come with (a) or (b). A run with `New` outputs alone, such as Open or
the first of the [examples](#two-worked-examples), pushes no version on the
nodes it read, so on which node its Undo is asked for, and its Redo once the
added node is gone, has to be said. And where every node of the run has to be
free for the Undo, a background task that holds one of them refuses it for all.

The rule that every finished run pushes a version covers each input that an
output replaces. For a node that a run adds, the first version of its history is
the one the run made. The run's values, which a version holds today
(`Version::op_run`), would be held once for the run, and each version the run
made would lead to them.

## Values

Decided by the maintainer: an op outputs **values** as well as objects. An
op's outputs are of three sorts:

- **Objects**, its output ports, each `Replaces` or `New`
  ([Port roles](#port-roles)).
- **Values**: named, typed measurements of the run, small enough to show and
  to serialise. The tree already computes many and returns them in report
  structs, for example:
  - Calibrate Colour Model's held-out leftover,
    `ColourCalibration::held_out_leftover_stops_rgb`, in stops per channel
    ([`colour_model/calibrate.rs`](../../crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs));
  - bundle adjustment's median reprojection residual before and after the
    solve, `BundleAdjustReport::median_residual_before` and
    `median_residual_after`, in pixels
    ([`reconstruction/bundle_adjust.rs`](../../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs));
  - how well the measurements agree when a reconstruction is scaled to their
    median, `ScaleFactorStatistics` (`median_absolute_deviation`,
    `max_abs_deviation_percent`, `disagrees`) in
    [`measurement_scale.rs`](../../crates/sfmtool-core/src/reconstruction/measurement_scale.rs);
  - Refine All Normals' median turn, `RefineNormalsReport::median_turn_deg`,
    in degrees.
- **The narrative**: the sentence a person reads in the Action Log, built
  from the values. It is built (`Op::text`, [ops.md](../ops.md)), and the
  viewer writes it for Refine All Normals, Expand All Track Views and Prune Covered
  Observations, and
  `sfm xform` prints it for every op an option runs. It
  is to replace the other summary sentence Refine All Normals has, core's
  `progress_info!`
  ([What one operation costs today](#what-one-operation-costs-today)).

Values are described in the same schema language as params: field types
([Field types](#field-types)), units and doc comments. So `sfmtool-params` describes both the settings that go into
an op and the values that come out. A report struct derives `Values`, a
sibling of `Params` that shares its field types, its schema and its JSON
writer (the `ValueField` half of `ParamField`) but asks for no `Default`,
states no default and no range in its schema, and refuses no value for
leaving a range: a run reports what it measured. `Schema::check_values`
checks a report's value against its schema, as `check_defaults` checks
settings ([params.md](../params.md)). Decided by the maintainer: values have
this trait of their own and do not derive `Params`, because a report has no
meaningful default, which `Params` requires, and a measured value must not be
refused for leaving a range, which `Params::check` does. The schema of a param and of a
value carries its unit and, where two different quantities share a unit,
the quantity it is, and it says which values are optional: a value that a
run can leave null, such as a calibration's colour test where none was read
([The colour steps' values](#the-colour-steps-values)). A number a run can
leave unmeasured is an `Option` in the report struct, `None` in Python and
`null` on the wire, never `NaN`: the normal steps' reports already hold theirs
that way (the grown plane's `agreement()`,
`RefineNormalsReport::mean_agreement`), so the derive placed on them in step
2 writes no `"nan"`. A `NaN` stays only where it is a computed value, or a
missing sample in a raster or per-cell array that numpy carries as a float
array. A pipeline's check reads both ([Pipelines](#pipelines)). The `Op` trait's `type Values` is
bound to such a struct ([The `Op` trait](#the-op-trait)), and `DynOp::run`
returns the values as the dynamic JSON-like value beside the output objects.

**A report is values, not a port.** There is no port role for a report
(such as a `Side` role) and no `Report` object type, because a report is not
something a later op reads: by the rule in
[Values versus object state](#values-versus-object-state) it is a value, and
as a value it has a schema, so every surface can show it, serialise it and
bind to it without a hook per object type. An op that makes no object, such as Find
Points, has values only.

### Values keyed to an object's elements

A value can be keyed by the index of an object's elements: per image, per
camera or per point, for example `residual: PerPoint<f32>` or
`turn_deg: PerPoint<f64>`. Reports that no op returns yet hold such arrays without saying what
they are keyed by: `ReprojectionNoise::per_camera_sigma_px`
([`analysis/reprojection_noise.rs`](../../crates/sfmtool-core/src/analysis/reprojection_noise.rs))
is one entry per camera. A value per point, per image or per camera is built as
`PerElement<E, T>` ([params.md § A value per
element](../params.md#a-value-per-element)), whose entries
carry the index of their element. One per face, or per element of any other object
type, has no element type yet.

In general a value keyed to elements names two things in its schema: a **port**
of the op and an **element type** of that port's object type ([Index
maps](#index-maps)), such as the faces of the `mesh` port. The field type is
`PerElement { port, element, item }`, of which `element` and `item` are built. It
names no port today, since each op that reports one has one output, and its indexes name the elements of the
reconstruction the run returned ([ops.md](../ops.md#why-it-is-shaped-this-way)).
A schema may go on leaving the port out where exactly one of the op's ports fits
by the rule below, so the reports in core that hold one need no port's
name. Where several fit, the field names one, as `#[value(port = "mesh")]`. A
registration test would check that the port exists and that its object type has
the element type.

The port says which version the indexes name:

- a **`Replaces`** port: the object the run returned on it, which is the next
  version, or the input as it was given where the output is unchanged. This is
  the rule every such value follows today. A field that declares the input names the
  input instead, as described below;
- a **`New`** port: the new object as the run returned it, which is the first
  version of its history;
- an **input** port that no output replaces: the input as it was given. An op
  with values only, such as Find Points, has no other port to name, and an op
  that makes a mesh can report on the images it read.

A value can also name an input that an output replaces, for what the run found
of the elements it removed. This is decided by the maintainer and not built. The
field declares that its indexes name the input as it was given, pending edits
included, and without that declaration they name the object the run returned:

- **The schema says which version the indexes name**, for every keyed value, and
  not only for one that names the input. A caller reads it on every surface: in
  `Schema::to_json` and in the doc of an entry's `index`, in
  the reply of `get_op_values`, in the viewer, and in Python, whose `op_info` gives the
  settings of an op and nothing of its values, and gains their schema with this. A caller
  that has only a record's index cannot tell an input's index from a result's, since both are
  whole numbers from 0.
- **The viewer keeps the records with the version the run made**, as it keeps
  those that name the result. It selects no point in the result by them, since
  the index there is another point's, or no point's. A caller finds a surviving
  element of the result through the map of the output.
- **A value has one version**: a run that reports on the result and on the input
  holds two values.

Each entry carries its element's index, and there is one entry
for each live element of the object the indexes name.

What each surface does with a keyed value:

- **The viewer** keeps the entries with the version the run made. It would show a
  per-image value as an Image Browser column and
  a per-point value as a Track Table column, and scalars in a read-only
  property sheet under the Action Log entry, built by the same sheet model as
  the params. Today the Image Browser is a strip of thumbnails with no
  columns ([gui/multi-panel-image-browser.md](../gui/multi-panel-image-browser.md)),
  and the Track Table's columns are the stored and computed track table
  columns ([gui/track-table.md](../gui/track-table.md)), so both would gain
  columns from op values. A per-point value as a colour source in the 3D
  view is also proposed, but
  [gui/point-cloud-rendering.md](../gui/point-cloud-rendering.md) § "Non-goals"
  rules out colouring the cloud by a track table column, so that part waits
  on the maintainer ([Open questions](#open-questions)).
- **MCP** gives the count of entries in the reply, and `get_op_values` reads the
  entries of the points, images and cameras a call names. An output schema is not
  built.
- **Python** gets a typed result object, with per-element values as numpy
  arrays.
- **A pipeline** can bind a later step to it ([Pipelines](#pipelines)).

Because the key is an object's index, the index maps of the edited-object
pattern apply ([Every object type is an edited object](#every-object-type-is-an-edited-object)):
a per-point value measured at one version can be followed to the current
version through the `PointMap`s between them, as the selection is followed
today, and a value keyed to another element type through the maps of that type.

### Values versus object state

The rule: what a later op reads belongs in the object, as a `Replaces`
output; what describes what the run found is a value. A calibrated colour
model is object state, since the renders that follow read it; the held-out
leftover measured while calibrating it is a value. Promoting a value into an
object, so that it is stored in a file, is a file format change, made as
[formats/format-versions.md](../formats/format-versions.md) says.

Object state can come from a measurement rather than from an edit. The
colour test is the case in the tree today: `calibrate_colour_model` reads it
through the model it fitted and stores it in the calibration record's
`colour_test` (`StoredColourTest` in
[`sfmtool-sfmr-format/src/colour_model.rs`](../../crates/sfmtool-sfmr-format/src/colour_model.rs)),
and Clear Inconsistent Colour and the masked-plane normal judge by that
stored test rather than reading it again
([core/reconstruction/colour-model.md § The colour test of a calibration](../core/reconstruction/colour-model.md#the-colour-test-of-a-calibration)).
By the rule above the stored test is object state: an op that uses it reads
it from the reconstruction on its input port, as it reads the
reconstruction's points. It is not a level in resolving a setting. A param
is a literal, a binding to an earlier step's value, or its default
([Pipelines](#pipelines)), and nothing else.

### Staleness of measured object state

Object state can be derived from a measurement of the rest of the object,
and a later op can change what it was measured from. Two things then need an
answer: how an op that reads the state knows that it still describes its
input, and what an op that changes the input does with it. Neither is
decided. This section states the problem on the colour test, the one case in
the tree today, and the approaches worth weighing.

**The colour test today.**

- **What it records**: the settings it was read at
  (`StoredColourTestOptions`: the two quantiles, `min_null_pairs`, the two
  pair limits, the sampler and the sampler rule's threshold) and the patch
  resolution (`resolution`), beside what it found: the floors, whether they
  were fitted, the bar, the minimum region, the null source and the counts
  `null_pair_count` and `null_view_count`
  (`StoredColourTest` in
  [`colour_model.rs`](../../crates/sfmtool-sfmr-format/src/colour_model.rs)).
- **How a reader checks it**: `ColourTest::from_stored`
  ([`inconsistent_colour/colour_test.rs`](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_test.rs))
  returns the stored test only where its settings and its resolution equal
  those of the call, and compares nothing else. The masked-plane normal
  takes it through `EditedReconstruction::base_colour_test`, which makes the
  same comparison at the default settings. The counts are a record of what
  was read, not a check: nothing compares them with the reconstruction, and
  none of the approaches below makes them one.
- **What the operations do with it**: only a calibration writes it.
  `calibrate_colour_model` always reads it again, and
  `calibrate_uncalibrated_images` reads it again where it calibrated an
  image. Every other operation carries it with the model
  ([colour-model.md § The operations](../core/reconstruction/colour-model.md#the-operations)),
  and for an edit of points or observations that is a choice the colour
  model spec makes and gives the reason for: the bar is a far quantile over
  the views of every point, which a few changed points do not move, and a
  second run of Clear Inconsistent Colour judges by the bar the first did
  ([colour-model.md § The colour test of a calibration](../core/reconstruction/colour-model.md#the-colour-test-of-a-calibration)).
- **The open case**: a removal of images (`subset_by_image_indices`, which
  also serves an image filter and `sort_images_by_name`) keeps the test,
  although after a removal the views the null was read from are no longer
  all in the reconstruction. Nothing in the test records which images they
  were, so no reader can tell.
- **Reading it again costs**: it renders every view of every point three
  or four times and needs the photograph of every image a point observes, so
  an op that measures it again on its own may read every photograph of the
  reconstruction.

**The approaches.**

- **(a) Declared effects.** The stored state declares the dependencies it
  was read from: for the colour test, the calibrated images' photographs and
  records, and the poses, points and observations the views were rendered
  from. Each op declares in its `OpMeta`, beside its requires and produces
  facts ([The `Op` trait](#the-op-trait)), which of those dependencies it
  changes and, for each, whether its output keeps the state, measures it
  again or clears it; the declaration is metadata, not prose in the op's
  spec. A registration test checks that every op covers every dependency it
  changes. This puts the colour model spec's choices in one checked place,
  and the pipeline check can say before a run which step will read
  photographs to measure the state again. The test checks that a declaration
  exists, not that it is true of what the run does. It also needs a default
  for an op that declares nothing. "Measure again where the run holds what
  that needs" can read every photograph without anyone having asked for it;
  clearing is the safer default, since the next op that needs the state then
  reads its own and says so
  ([Where a figure came from](#where-a-figure-came-from)).
- **(b) Checked where it is used.** The stored state records a fingerprint
  of what it depends on, and the op that reads it compares the fingerprint
  with its input, as `ColourTest::from_stored` already compares the settings
  and the resolution, and reads its own where they differ. No op that edits
  needs to know about the state. The cost is choosing a fingerprint that
  holds the right things and leaves out, on purpose, what should not make
  the state stale: for the colour test it would hold which images the null
  was read from and leave out points and observations, so that point edits
  keep the test as they do now. Stale state also stays in the object and is
  saved with it until an op that reads it reads its own, so a surface that
  only shows the stored state has to make the same comparison or say that
  it did not.
- **(c) Content hashes as the fingerprint.** A `.sfmr` file already holds
  hashes at two granularities. `content_hash.json.zst` holds one XXH128 per
  section (`metadata`, `cameras`, `rigs`, `frames`, `images`, `points3d`,
  `tracks`, `measurements`, `colour_model`, `derived`) and `content_xxh128`
  over them (`ContentHash` in
  [`types.rs`](../../crates/sfmtool-sfmr-format/src/types.rs), computed by
  the writer through `sfmtool-archive-io`). A section hash is too coarse for
  the colour test: `points3d` covers every point's position, patch frame and
  bitmap, and `images` every image's pose and per-image columns, so any
  point edit or any pose change would make the test stale, the opposite of
  the choice above; and the `colour_model` section, which holds the test,
  cannot be recorded inside itself. Per image, an `embedded_patches` file
  holds `images/image_file_hashes`, the XXH128 of each source image file;
  a `sift_files` file holds `images/sift_content_hashes`, the hash of each
  `.sift` file, instead, and the image file's hash is in the `.sift` as
  `image_file_xxh128`. Recording the image file hashes of the images whose
  views formed the null would settle the open case: a removed image's hash
  is missing from the input, and a hash names an image whatever its index,
  so a reordering keeps the test. In memory, the per-image hashes are
  columns every edit carries, as `subset_by_image_indices` carries them
  ([`edit.rs`](../../crates/sfmtool-core/src/reconstruction/edit.rs)), but
  the section hashes are not: an edit gives its output an empty
  `ContentHash`, and `EditedReconstruction::base_content_hash` computes one
  on demand by serialising the whole value and hashing it, the patch
  bitmaps dominating the cost. Either kind of hash says that something
  changed, not whether the change matters.
- **(d) Generation counters in the edited object.** Each part of an edited
  object (its images, cameras, points, observations, colour records) carries
  a counter that an edit of that part increments, and a measurement records
  the counters it read. The edited-object pattern
  ([Every object type is an edited object](#every-object-type-is-an-edited-object)) makes
  this natural, and `EditedReconstruction` already holds the coarse form of
  it: its `BaseMeasures` keep the reprojection noise, the minimum point depth
  and the colour test measured once per base, shared by every version on
  that base, and a new base starts with none
  ([`edited.rs`](../../crates/sfmtool-core/src/reconstruction/edited.rs)).
  Counters cost nothing to compare and work in memory, but not across a
  save unless they are stored, which is a format change, and a file read
  back has to start them from something. Every op that builds its output has
  to increment the counters of the parts it changed, which is (a)'s
  declaration in another form, and a counter, like a hash, says that a part
  changed, not by how much.
- **(e) Always clear on any change to a dependency.** The simplest rule and
  the safest. It needs the dependencies, from (a), (c) or (d), but no choice
  per op. It costs the reading the colour model spec avoids for point edits:
  after a point edit the next op that needs the test reads it again, from
  every photograph, and a second run of Clear Inconsistent Colour reads it
  from a population without the views the first retired.

The approaches combine: (b) with per-image hashes from (c) as the
fingerprint, with counters from (d) for what changes in memory, or (a) with
(e) as the default for an op that declares nothing. For the colour test's
open case one is clearly better: recording the image file hashes of the
null's images and comparing them where the test is used, (b) with (c),
decides a removal and a reordering of images without a rule per op, and
keeps point edits out as the colour model spec wants. In a `sift_files`
reconstruction the hash would come from each image's `.sift`, which the
reconstruction does not hold. Which approach holds
in general, for measured state other than the colour test, is open
([Open questions](#open-questions)).

**The format change.** Recording anything more in the test, such as the
image file hashes, adds keys to the `colour_test` object of
`colour_model/metadata.json.zst`'s `calibration`, which is a new `.sfmr`
version, as [formats/format-versions.md](../formats/format-versions.md)
says. A file at the current version, which records the settings and the
resolution only, reads with its test checked by those two, as now.

### Where a figure came from

An op says where each figure it used came from: read in this run, or taken
from its input object's stored state. This is a feature of the values
schema, not a field each op invents. A value, or a group of values read
together, can be marked as having a source, and the run then fills, beside
it, either `stored`, where the op took it from its input's stored state, or
`read`, where the op read it in this run, with the reason a stored one was
not used. The reasons are the op's own, listed in its values schema, so
every surface shows them and the narrative names them the same way.

Clear Inconsistent Colour's colour test is the example. The group is the
figures it judges by (the floors, the bar, the minimum region, the null
source and counts, whether the floors were fitted, and the settings and
patch resolution of the test), and its source is `stored` where the op
judged by the colour model's test, or `read` with one of the reasons
`ColourTest::from_stored` can decline the stored test for: none stored,
other settings, or another patch resolution. Whatever the open question of
[Staleness of measured object state](#staleness-of-measured-object-state)
settles adds its own reason, such as a stored test read over images the
input no longer holds. The masked-plane normal, which takes the same test
through `EditedReconstruction::base_colour_test`, marks it the same way.
Today the `sfm xform` summary names what the bar was read from,
`read from N null views of P near-identical pairs`
([`xform/_inconsistent_colour.py`](../../src/sfmtool/xform/_inconsistent_colour.py)),
and the line is word for word the same whether the test was stored or read
in the run.

A figure a step takes from an earlier step through a binding is a param, not
a value, and its source is in the step's record of its params
([What a step records about its params](#what-a-step-records-about-its-params)).

### Live and final values share names

`Progress::value(name, x)` already reports named numbers during a run
([gui/operation-progress.md](../gui/operation-progress.md) § "A value is not
a message"). Bundle adjustment reports `"cost"` (`COST_VALUE`) before each
round's first iteration and after each iteration, and `"kept observations"`,
with `"noise"` where a per-image release weighs a prior at it, before a
round's first cost
([`geometry/bundle_adjust.rs`](../../crates/sfmtool-core/src/geometry/bundle_adjust.rs)),
but its report holds no final cost of the solve it returns, only the costs a
scanlines race compares (`ScanlinesRace`). A value output can declare that it is
also reported live under the same name, so a panel can plot a cost as it
falls and then show the final one from the same schema.

### The colour steps' values

Clear Inconsistent Colour and Calibrate Colour Model are a second worked
example beside Refine All Normals, because they already measure figures,
store one of them in the reconstruction and reuse it.

**Clear Inconsistent Colour.** Its report is
`ClearInconsistentColourReport`
([`inconsistent_colour.rs`](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs)).
These fields are values: `bar`, `min_region_texels`, `null` (what the bar
and the minimum region were read from), `null_pair_count`,
`null_view_count`, `noise_floors_levels` (per plane, the two noise floors
in stored levels), `noise_floors_fitted`, the counts `counts`, `flat`,
`surface` and `images` (one per image), `points` (one per point of the
input), `observations` (one decision per observation of the input, in its
track order: a value keyed by the input's track rows, with the read and
flagged texels and the direction of the flag), and `reference_changes` (one
record for each point whose reference view had a flagged texel: the image
before and after, that view's flagged share, and the outcome, keyed by the
input's point index).

Three fields describe the edit rather than measure it:

- `dropped_points`, the points dropped in the input's numbering, is the
  index map of the `Replaces` output: the viewer builds the map from it
  with `RowMap::by_removal`
  ([`state/edits/inconsistent_colour.rs`](../../crates/sfm-explorer/src/state/edits/inconsistent_colour.rs)).
  Under the runner the map goes with the output object, and the narrative
  counts the dropped points from it, as the `sfm xform` summary does now.
- `changed`, whether the output differs from the input, decides whether
  the output is a new version at all: the viewer pushes none where it is
  false (`Finished::NoChange`). Under the runner it is how the op reports
  an output that `Replaces` its input with an equal value.
- `remade`, how the bitmaps and readings of the points whose reference
  changed were left (`NothingToRemake`, `RenderedAgain` or `Cleared`),
  describes what the output holds: with `Cleared` an image had no
  photograph, the stored bitmap column was dropped, and the readings of
  those points were cleared. The run decides it, from the photographs it
  had, so it cannot be a produces fact declared in advance; it stays a
  value, and the narrative says what it means, as the summary does now.

These are proposed:

- `held_out_view_spread_common_stops` and
  `held_out_view_spread_chromatic_stops`:
  the view spreads the expected error was built with, read from the
  input's calibration record, and `0` where it holds none, as
  `ColourTest::from_stored` takes them now;
- the per-image record standard errors the expected error's record term was
  built from, as the input's colour model held them, a per-image value; the
  calibration record holds them today as
  `image_record_standard_errors_stops_rgb`, and the value takes whatever form
  the record holds;
- `colour_test_options` and `resolution`: the settings and the patch
  resolution of the test it judged by, so that the values of a run that used
  a stored test say what that test was read at;
- the source of the test's figures, stored or read and why
  ([Where a figure came from](#where-a-figure-came-from)).

Its `sfm xform` summary prints the bar, the minimum region and what they
were read from, and then only `noise floors fitted` or `noise floors not
fitted, too few compared texels`: the floors are in the report and not
printed. A narrative built from the values gives the floors and the test's
source.

**Calibrate Colour Model.** It is an op ([ops.md](../ops.md#the-ops)). Its output
`Replaces` the reconstruction, and
the fitted model with its calibration record, the stored colour test
included, is object state. Its report is `ColourCalibration`
([`colour_model/calibrate.rs`](../../crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs)),
and two of its fields are not values, being object state of the output:
`point_view_direction_terms`, the points' terms, and `model`, the fitted model.
`StoredColourModel::from_calibration`
([`colour_model/stored.rs`](../../crates/sfmtool-core/src/reconstruction/colour_model/stored.rs))
stores it, or the identity model where `state` says no image was
calibrated.

Every other field is a value:

- for the run: `state` (whether any image was calibrated), the counts
  `point_count`, `observation_count`, `common_texel_count` and
  `clipped_texel_count`, the held-out leftover per channel in stops,
  `held_out_leftover_stops_rgb`, its parts `held_out_leftover_common_stops`
  and `held_out_leftover_chromatic_stops`, the same leftover in stored
  levels, `held_out_leftover_levels_rgb`, the spread of one view's own
  error, `held_out_view_spread_common_stops` and
  `held_out_view_spread_chromatic_stops`, the ratios
  `held_out_record_variance_ratio_common` and
  `held_out_record_variance_ratio_chromatic`, the figures of the view-direction
  terms, `view_direction_term`, the spread with no model applied,
  `uncorrected_spread_stops_rgb`, how the fit went (`keep_passes`,
  `judged_fit_returned`, `rounds`, `converged`), and `options`, the
  settings the calibration ran with;
- per image: `image_connected_sets`, `image_observation_counts` and
  `image_record_standard_errors`;
- per camera: the vignetting at the covered radius,
  `camera_vignetting_log2_gains_at_covered_radii_rgb`, with
  `camera_vignetting_standard_errors_stops_rgb`,
  `camera_vignetting_f_values`, `camera_vignetting_p_values` and
  `camera_vignetting_reasons`, and the response's
  `camera_response_coefficient_standard_errors`, `camera_response_z_values`
  and `camera_response_reasons`.

`from_calibration` also copies some of these values into what it stores:
per calibrated image its standard error beside the model, and in the
calibration record the connected sets, the point and observation counts,
the held-out leftovers and the options. Those copies are object state of
the output, which later ops read, as Calibrate Images Not Calibrated reads
the connected sets and the held-out leftover; the report's fields are the
values of this run. No field describes the edit: whether the output
differs from the input is found by comparing its model and terms with the input's,
as the op does before it returns.

One value is proposed:
`colour_test`, the test the run read and stored, in the form Clear
Inconsistent Colour's values give it (the floors in stored levels, the bar,
the minimum region, the null source and counts, whether the floors were
fitted, and the settings it was read at), or null with the reason none was
read: a calibrated image whose photograph was not read, or a reconstruction
the test cannot be read on (`can_clear_inconsistent_colour` refuses it).
Its schema marks it optional. Today the test is in the
output's model only, so no value describes the reading the run made.
Calibrate Images Not Calibrated, an op too (`UncalibratedImageCalibration` in
[`colour_model/calibrate_images.rs`](../../crates/sfmtool-core/src/reconstruction/colour_model/calibrate_images.rs))
gains the same value, null also where it calibrated no image and so read no
test.

**The stored test as a first use of object state.** Clear Inconsistent
Colour and the masked-plane normal already read the calibration's stored
floors and bar from their input, where the stored settings and resolution
match theirs. Under this draft they decide the same; what changes is that
their values and narrative say so
([Where a figure came from](#where-a-figure-came-from)). How they would know
that the stored test no longer describes their input is open
([Staleness of measured object state](#staleness-of-measured-object-state)).

**Binding a later step to a calibration's value.** A binding joins a value
to a param that is the same quantity. Calibrate Colour Model renders each
view's tile with `ColourCalibrationOptions::sampler`, and Clear Inconsistent
Colour renders the views it judges with
`ClearInconsistentColourOptions::sampler`; both are a `SamplerChoice`
([`camera/sampler.rs`](../../crates/sfmtool-core/src/camera/sampler.rs)),
the sampler each view is rendered with. A later step can judge with the
sampler the model was calibrated with by binding its `sampler` to the
calibration's `options.sampler`, with `.` between the fields of a nested
value:

```json
{
  "steps": [
    { "id": "calibrate", "op": "calibrate_colour_model", "params": {},
      "enabled": true },
    { "op": "clear_inconsistent_colour",
      "params": { "sampler": { "from": "calibrate.options.sampler" } },
      "enabled": true }
  ]
}
```

The calibration stores the test it reads at Clear Inconsistent Colour's
default settings (`read_colour_test_to_store` in
[`inconsistent_colour.rs`](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs)).
So where the calibration ran with another sampler than the default, the
second step's settings differ from those of the stored test, and it reads
its own, which its values say, with the reason "other settings"
([Where a figure came from](#where-a-figure-came-from)).

Because the schemas carry the quantity ([Values](#values)), the check before
the run refuses a binding between two different quantities. The colour
test's `bar` is a bar on the statistic `q` (`StoredColourTest::bar` in
[`colour_model.rs`](../../crates/sfmtool-sfmr-format/src/colour_model.rs)),
while the limits of the masked-plane normal's `FlaggedViewPolicy`
([`masked_plane/colour.rs`](../../crates/sfmtool-core/src/bench/normal/masked_plane/colour.rs))
and Clear Inconsistent Colour's `max_flagged_share_surface` and
`max_flagged_share_flat` are shares of flagged texels, so binding either to
`calibrate.colour_test.bar` is refused before the run. A unit alone does not
always tell two quantities apart: Fill Surface Gaps'
`FillSurfaceGapsOptions::keypoint_sigma_px` and a reconstruction's
reprojection noise are both in pixels, but its doc comment says the
reconstruction's own residual is not that number
([`fill_surface_gaps.rs`](../../crates/sfmtool-core/src/bench/fill_surface_gaps.rs)),
which is why the schema names the quantity where a unit is shared.

A chain that calibrates, masks through the model and calibrates again
through the masks reads each round's figures from the values of the round
before, and the run's record
([The run's record as JSON](#the-runs-record-as-json)) shows each round's
values side by side.

## Every object type is an edited object

A reconstruction already flows through the viewer as an edited value:
`EditedReconstruction` holds an immutable base behind an `Arc`, an overlay of
pending point edits, a materialisation that merges them into a new base, and a
`PointMap` saying where each index went
([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md),
[gui/document-model.md](../gui/document-model.md)). The draft proposes that
every object type follows the same pattern. To join it an object type provides:

- an immutable base, shared by `Arc`;
- an overlay type for edits not yet merged, which may be empty for an object
  type that is only ever replaced whole;
- a materialisation that merges the overlay into a new base;
- an index map between two versions for each of its element types, which the
  surfaces use to carry a selection or a reference across an op.

The `Reconstruction` object type carries `EditedReconstruction`. When an op asks for
the base value, the runner materialises once and hands the same base to every
op that asks. Today each op does that itself: Refine All Normals merges the
pending edits and puts the row map in its output, as the viewer's other bulk edits
do in their jobs, and core's `refine_normals`
then wraps the value in a new `EditedReconstruction` of its own.

### Index maps

An index map is per **element type**: the sort of element that an index of the
object names. Each object type declares its element types, and a next version
comes with one map for each:

| Object type | Element types |
|-------------|---------------|
| reconstruction | points, images, cameras, and the rows of each stored measurement |
| track | observations |
| triangle mesh | vertices and faces |
| image set | images |
| an object type that is only ever replaced whole and has no index a surface holds | none |

`element type` follows **object type** and **field type**
([GLOSSARY.md](../GLOSSARY.md) § "Settings described by a schema"), where *kind*
is the word not to use. `ElementType` would be an enum in `sfmtool-params`,
since the field types `ElementRef` and `PerElement` name it.

The rules are the same for every element type:

- **A map answers two questions**, as `PointMap` does: where an index of the
  input went (`forward`), and where an index of the output came from
  (`inverse`). Either can be nowhere, for an element the run removed or made.
- **A map is one-to-one on the elements that survive.** The viewer follows an
  index back through an undo with `inverse`, and `History::follow` relies on it.
- **Every map is stated.** An op that moved no index of an element type returns
  the identity for it, and one that rebuilt the elements returns a map that
  leads every index nowhere. A missing map would have to mean one or the other,
  and a surface would guess.
- **Unchanged is the identity** for every element type of the object.
- **An object type with no element types** has an empty set of maps. Nothing can
  be selected in it by index, and no value can be keyed to its elements.

`PointMap`
([`edited.rs`](../../crates/sfmtool-core/src/reconstruction/edited.rs)) holds
nothing that is particular to points, only indexes, and would serve every
element type under a more general name. For a reconstruction only the points
have a map in an op's output today. Maps of its other elements exist beside the
ops. `History` keeps a `MeasurementMap` beside each step's `PointMap`, for the
edits that renumber measurement rows. Core's `sort_images_by_name` returns each
image's new index
([`sort_images.rs`](../../crates/sfmtool-core/src/reconstruction/sort_images.rs)),
by which the viewer renumbers the images that the bench's observations name.
`History` keeps no image map, and the viewer follows the selected image by its
name ([gui/edit-history.md](../gui/edit-history.md)). The bench, a value per
image and a param that names an image by index all need the image map of an op
that removes or renumbers images.

What is still open is listed under [Open questions](#open-questions): a map
where several elements become one, and whether an observation of a
reconstruction, which is a place in a point's track and has no index of its own,
is an element type.

### Two worked examples

The two ops here are imagined. Neither exists, and they are used only to check
the rules above.

**Extract Mesh**, from a reconstruction to a triangle mesh.

| Port | Role | Object type |
|------|------|-------------|
| `reconstruction` | input | reconstruction |
| `mesh` | `New` | triangle mesh |

Its values are the counts of vertices and faces, and `view_count`, one entry per
face of the `mesh` port: how many images see the face.

- No output replaces the reconstruction, so its node gets no version and is not
  locked while the op runs. The viewer adds a node for the mesh, and the indexes
  of `view_count` name the faces of that node's first version. There are no
  maps.
- An op that also moved each point onto the mesh it made would declare a second
  output, `reconstruction`, which `Replaces` its input. The run then returns a
  mesh and a reconstruction, the reconstruction with its maps, or unchanged
  where no point moved, and one Undo takes back both.
- `sfm xform` would refuse the op without a destination for `mesh`.

It shows two things missing:

- **A link from one object to another.** Which points a vertex was made from is
  not an index map, since a map leads between versions of one object. It would
  be a value per vertex of `mesh` that holds element references to points of
  `reconstruction`. To follow such a reference later, the run has to record
  which version of each input it read, and `ElementRef` has to be allowed as the
  field type of a value.
- **The display transform of a new node.** The mesh is in the reconstruction's
  own frame. A new node starts at the identity transform (`History::new`), so
  beside a reconstruction drawn under another transform the mesh would be out of
  place. The viewer needs to know which input a new object shares its frame
  with.

**Decimate Mesh**, from a triangle mesh to one with fewer faces.

| Port | Role | Object type |
|------|------|-------------|
| `mesh` (input) | input | triangle mesh |
| `mesh` (output) | `Replaces("mesh")` | triangle mesh |

Its params are a target count of faces and, as an `ElementSet` of faces of the
input, the region to decimate. Its values are the counts, and `moved_by`, one
entry per vertex of the output `mesh`: how far the vertex moved.

- The run returns the next mesh with a vertex map and a face map. The viewer
  puts each selected face through the face map: a face that was kept stays
  selected at its new index, and one that was removed leaves the selection. An
  Undo puts the selection back through `inverse`, and does not select the
  removed faces again, as for a point today.
- `moved_by` names the vertices of the mesh the run returned. It has no entry
  for a removed vertex, which the vertex map leads nowhere.
- A mesh that already has few enough faces is unchanged. In the viewer the run
  still makes a version, which shares the mesh of the one before it.
- Where the kept elements stay in their order, `RowMap::by_removal`, given the
  removed indexes, already builds each map.

It shows one thing missing: **an element made from several**. Collapsing an edge
makes one vertex of two. Under the one-to-one rule the op says that one of the
two survives, moved, and that the other is gone. A selection of the other is
then lost, although the vertex that stands for it is known.

## Images as a port

The normal steps read photographs through `ProjectedImage<'a>`, which borrows
an image's camera, pose and `TiledPhotograph`. An `Arc<dyn Any>` payload cannot
hold a borrow, so a set of images cannot be passed as `ProjectedImage`s. The
approach to try is an `ImageSet` port whose object owns its decoded
photographs behind an `Arc`, from which an op borrows `ProjectedImage`s inside
`run`. Core's `ReadViews::views` and Python's `ImagePyramidSet` are
the two places that already build such a set today.

This also makes it visible in a pipeline which steps read photographs, which
`reads_photographs` says in Python today. It is to be tried and evaluated, not
decided: an image set held for a whole pipeline costs memory that a step
reading its own photographs through the shared photograph cache does not.

[workspace-cache.md](workspace-cache.md#images-as-a-port) proposes an
alternative for a reconstruction's own photographs: each run reads them through
a cache of the workspace's files, given in its context, and no port carries
them. If that is adopted, an image port is left for images an op makes that are
not files of the workspace.

## The `Op` trait

This section is the proposal. The trait as built, in `sfmtool-ops`, is in
[ops.md](../ops.md#rust-api), and differs: `check` has a part for the settings
alone, a run's context holds the workspace's cache and nothing else, the output
has index maps and can say "unchanged", and the op
writes its texts. `OpMeta`'s cost class and whether a run can be cancelled are built;
its category and the requires and produces facts are not.

A new crate, `sfmtool-ops`, sits above core and defines:

```rust
pub trait Op {
    /// The op's name on the wire, in Python and on the command line.
    const ID: &'static str;
    type Params: Params;   // a core *Options struct
    type Inputs: Ports;
    type Outputs: Ports;
    type Values: Values;   // the op's report struct, deriving `Values`

    fn meta() -> OpMeta;

    /// A cheap refusal, asked by menus every frame: no file reads.
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), Refusal>;

    fn run(
        inputs: Self::Inputs,
        params: &Self::Params,
        ctx: &OpContext,
        progress: &Progress<'_>,
    ) -> Result<(Self::Outputs, Self::Values), OpError>;
}
```

`OpMeta` holds a title, a description, a category, a cost class (which
background queue it runs on), whether it can be cancelled, and the
**requires** and **produces facts**: what an input must hold and what the
output will hold, such as inline keypoints, patch frames, a posed image,
embedded patches, or patch surfaces. `OpContext` carries what a run shares
across ops, such as the photograph cache and a region pool. A registry lists
every op.

`Op` has a `const ID` and associated types, so it is not object-safe, and a
registry cannot hold `dyn Op`. The registry holds a type-erased wrapper,
`DynOp`, which a blanket impl provides for every `Op`. A `DynOp` gives the
op's id and meta, the schemas of its params and its values, its lists of
input and output ports, and `check` and `run` that take the ports as
`ObjectValue`s and the params as the dynamic JSON-like value, `run`
returning the values in that form too. It converts the params to and from
the typed `Params` and downcasts the ports to the op's `Inputs`, so a port
of the wrong object type or a bad setting is an error, not a panic. Every surface and the
pipeline runner go through `DynOp`; a typed Rust caller calls the `Op`
directly.

The facts replace two hand-written checks: Python's `required_feature_source`
in `apply_transforms`, and the viewer's refusal gates such as `refit_refusal`
for the parts that are facts rather than state (a node being busy stays the
viewer's). They also let a pipeline be checked before it runs: a step whose
required fact no earlier step produces, and the input does not hold, is
refused before any photograph is read.

What each surface derives from the registry:

- **MCP**: each op's input schema and its parse into arguments. Tool names do
  not change. The examples in the catalog stay hand-written.
- **Python**: a generic binding, `sfmtool.ops.run(id, reconstruction, params)`,
  and a function per op, made from the registry in Rust, so the logic stays there
  as [STANDARDS.md](../STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)
  asks.
- **`sfm xform`**: its steps and flags.
- **The viewer**: one generic `start_op` in place of each `start_x` and
  `x_job` pair. It writes once what each pair writes today: resolving the
  target, locking the node, the version label, moving the selection through
  the index map, and the Action Log entry.

The cost is the `Command` enum's exhaustiveness: today the compiler finds
every `match` that a new edit has to join (`mcp/mod.rs`, `mcp/logged.rs`).
Registration tests take its place: each op has an MCP tool, a Python name,
and a menu entry or an explicit `gui: hidden`, as the
`test_*_registration.py` modules under `tests/rust_bindings/` check the
binding submodules today.

## Op families and op choice

The bench has two normal steps with one signature, in the submodules of
[`bench/normal.rs`](../../crates/sfmtool-core/src/bench/normal.rs):
`grown_plane_normal` and `masked_plane_normal`. Each is

```rust
fn …_normal(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &…Options,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError>
```

Each becomes an op of its own, with its own sheet, MCP tool, Python function
and Track View button, and all three belong to a **family**: an object-safe
trait, `TrackNormal`, which a configured op (an op together with its settings)
implements.

A param of field type **op choice** names a family and a default member. Its
value is `{ "op": "masked_plane_normal", "params": { … } }`. Refine All
Normals' params hold `normal: OpChoice<TrackNormalFamily>` in place of
the closed `RefineNormalsStep` (built: [ops.md](../ops.md)); the type
parameter is a marker type implementing `OpFamily`, since `sfmtool-params`
knows no op, and the registry supplies the family's members. The family's members are found in the
registry: its `DynOp` entries registered as members of the family, since
whether a type implements a trait cannot be asked at run time. The `op`
field names one by id, and that `DynOp` converts the `params` field to the
member's typed `Params` and builds the configured op, a `dyn TrackNormal`. The surfaces show the chosen op's own
settings:

- The property sheet shows a combo of the family's registered ops and the
  chosen op's sheet nested below it, and keeps each member's edited values
  when the person switches away and back.
- MCP's schema lists the members' ids with what each is good for, and the
  read-only tool `get_choice_settings` gives one member's settings
  ([params.md](../params.md#alternatives-are-listed-and-their-settings-given-on-request)).
- Python takes a configured op object or a dictionary.

An op choice's value holds only the params it was given. A property
sheet has to keep that: it sends the params the person set, not the whole
sheet, and its Reset of one param removes the key rather than writing the
default into it. Both are built
([params.md](../params.md#the-property-sheet-model)).

**Decided by the maintainer: a surface lists the alternatives and gives one
alternative's settings only on request.** The rule is for every choice between
alternatives with settings of their own, tagged variants included, and has no
size cutoff. The important part of the list is what each alternative is good
at, so every op of a family and every variant with settings carries a
**good for** text, apart from its `doc`, and a missing one is an error. The
maintainer extended the rule to the groups of settings inside an alternative: a
reply gives the alternative's own settings and lists each group by name, with
the first sentence of its doc, how many settings it holds and what opens it.
`sfm xform --op-help` and Python's `op_help` print every setting, since a
person can scroll and the command line has no second call.

A new member then appears on every surface with no other change.

What has to move out of `RefineNormalsStep`'s `match` arms in
`refine_normals.rs`:

- **`RefineNormalsStep::check()`** becomes the op's `check`.
- **Masked Plane's `warm_start`**, which the run clears for each point where
  it is set, because a per-cell state belongs to one patch. It is per-track
  state, not a setting: it moves out of `MaskedPlaneNormalOptions` into the
  op's input (an optional port), and the bulk edit passes none.
- **The measured patch surface.** Only Masked Plane measures one, so
  `refine_normals` matches on the step to decide whether to read the colour
  test, whether the run measures surfaces, and whether its summary says "with
  a measured patch surface". These become a produces fact the member declares
  (measures patch surfaces) and a setting of its own (`colour_reading`).
- **The report.** `NormalTurned` has one variant per step, filled from each
  step's `NormalEstimate`. The family needs a member-neutral summary
  (turned, unchanged with a reason, low confidence) and a per-member part
  that the member describes itself.

Refine All Normals is then "for each finite point, run a track op, then
commit", as Refit All Points is "for each point, run the fit, then commit"
([core/bench/refit-points.md](../core/bench/refit-points.md)). The mechanism
is a **for-each-point(track op)** combinator; Refine All Normals stays the
named op people see, with its own title and summary.

## The viewer's background operations become ops

Decided by the maintainer: the viewer's `background::Operation`
([`background/mod.rs`](../../crates/sfm-explorer/src/background/mod.rs),
[gui/background-tasks.md](../gui/background-tasks.md)) is replaced by `Op`.
Every task the background queues run is a `DynOp` run, and the struct and its
constants are removed. That also resolves the question this draft had open
about the word *operation* beside `background::Operation`: no second type of
that name is left.

### The struct's fields

Built for the twelve constants whose tasks run a registered op: their facts are in the
op's declaration, by the rules below, and the constants are gone. The rest of the
constants stay until their tasks are ops ([Every constant as an
op](#every-constant-as-an-op)). Either gives the `TaskDescription` that the queues,
the panel, the lock and the cancel work from
([gui/background-tasks.md](../gui/background-tasks.md#two-queues)).

`Operation` had six fields, and has five without `quiet`. Each moves as follows:

- **`name`** (what the panel, the refusals and the Action Log call it)
  becomes `OpMeta`'s `task_name`, the title in sentence case. It is declared beside
  the title, which is in title case, so that no text of a surface changes.
- **`cancellable`** moves into `OpMeta` and stays a declaration. The code
  says why: a kernel that never polls the cancel flag cannot be told from one
  that has not reached a poll yet, so nothing can infer it. The test that
  holds it to the claim, `every_operation_that_says_it_is_cancellable_really_is`
  in [`background/tests.rs`](../../crates/sfm-explorer/src/background/tests.rs),
  walks the registry and what is left of `Operation::ALL`. Every op and every
  constant says `true` today.
- **`queue`** (`Queue::Slow` or `Queue::Fast`) becomes `OpMeta`'s cost class,
  which the viewer maps to a queue. It stays fixed per op rather than
  estimated from the reconstruction's size, for the reason the spec gives:
  the same op always waits behind the same work. The maintainer has since decided
  one exception: a step that has to build index files runs in the slow queue
  ([workspace-cache.md § "Which queue a run that builds uses"](workspace-cache.md#which-queue-a-run-that-builds-uses)).
  So `CostClass` has a third value, `SlowToBuildClusterPatches`, which Resect Image
  declares, and gets one for the SIFT index and one for both files with the first op
  that needs it.
- **`kind`**, the Action Log `Kind` the task's row carries (`Edit`, `Bench`,
  `File`, `Display` or `Query(..)` among the constants), follows from the
  output port roles of what the run produced: `Replaces` a reconstruction is
  `Edit`, a track, `Replaces` or `New`, is `Bench`, any other `New` is `File`,
  and values with no object are `Query` or `Display`. A run with several outputs has the first of
  these that applies, in that order. Where this does not hold today:
  - Values alone do not choose between `Query` and `Display`. Find Points is
    `Query("find_points")`, named after the tool whose read it serves; the
    op declares that. No declaration of it is built, since the rule gives the kind
    and the lock of each of the twelve ops, and an op with no output has no description
    until then.
  - Create Track at Pixel and Find Nearby Tracks are `Bench`, but both put
    new tracks on the bench and commit them into the reconstruction. Find
    Nearby Tracks already writes its row as `Edit` when it committed points,
    so its kind is decided by what the run produced, which is what the rule
    does.
  - Live Evaluation is `Bench` and Camera Model Proposal is `Edit`, though
    neither pushes a version. Both are quiet, and a quiet task writes no row,
    so their kind is never read; the code says so for Track Table Columns,
    Track Table Reference Picks and Build Mipmaps.
- **`locks`** follows from the roles by default: each `Replaces` output locks
  its input's node, a `New` track locks the node whose bench it is put on, and
  any other `New` output or values alone lock none. An op
  may declare it where that is wrong. Every constant that pushes a version
  of its node locks it today, and Open and Load Demo Data, which make a new
  node, lock none, so the default holds for all. A run whose `Replaces` output is kept
  as a preview rather than installed locks none, as Camera Model Proposal
  does today ([Every constant as an op](#every-constant-as-an-op)).
- **`quiet`** is not a property of the op but of the run: who started it, the
  viewer keeping a panel current or a person or an agent asking. It becomes
  an argument of starting a run, so one op can run quietly or be asked for. Built:
  a run is quiet when it is started with `start_quiet_task`.
  Find Points and Track Table Columns show the case today: both compute the
  track table's columns with `TrackTable::compute` for the version at the
  cursor, one asked for by the `find_points` tool and one started by the
  Track Table panel.

The per-task `Job` closure goes with it. Today each starter builds a `Job`
(`Box<dyn FnOnce(&Progress) -> Finished + Send>`) that captures its inputs,
and the job returns one of sixteen `Finished` variants. The common one is
`Finished::Produced { value, map, version_label, text }`: the next value, its
`PointMap`, the version's label and the Action Log sentence. The others
carry a bench track (`BenchTrack`), the files an open read (`Opened`), a
report beside the value (`BundleAdjusted`, `Retriangulated`,
`SwitchedCamera`), and the like. Under the runner these are the run's
output objects, each handled by its port role, the index map, and its values
with the narrative built from them ([Values](#values)), so the eight
`*_job` methods left of the whole-reconstruction edits, and the job builders of the other
tasks, are removed.

### Every constant as an op

There have been 36 `Operation` constants, listed in `Operation::ALL`. Twelve are gone, since
their tasks run a registered op: Refine All Normals, Expand All Track Views, Prune
Covered Observations, Resect Image, Grown Plane Normal, Masked Plane Normal, Convert
to Patch Surfaces, Drop Patch Surfaces, Drop Colour Model, Fill Surface Gaps, Calibrate
Colour Model and Calibrate Images Not Calibrated. The other 24 are left. The table lists all 36:

| Constants | As ops |
|-----------|--------|
| Bundle Adjust, Convert to Embedded Patches, Convert to Patch Surfaces, Drop Patch Surfaces, Calibrate Colour Model, Calibrate Images Not Calibrated, Drop Colour Model, Clear Inconsistent Colour, Retriangulate All Points, Retriangulate All Points (consensus), Refit All Points, Refine All Normals, Fill Surface Gaps, Expand All Track Views, Switch Camera Model, Prune Covered Observations, Add Image to Tracks, Add Images, Resect Image (19) | ops whose output `Replaces` the reconstruction; slow cost class |
| Fit Track, Set Track Stage, Search Descriptors, Geometry Search (4) | ops on a `Track` port whose output `Replaces` the track; fast cost class |
| Grown Plane Normal, Masked Plane Normal (2) | the same, and the `TrackNormal` family: the ops Track View's buttons run and the ops Refine All Normals' op choice offers are the same ops |
| Create Track at Pixel, Find Nearby Tracks (2) | ops with an image and a pixel as params, whose outputs are `New` tracks on the bench and the reconstruction they are committed into, `Replaces` |
| Find Points (1) | an op with values only: the track table columns the cache lacks, which are per-point values |
| Compute colour residuals (1) | an op with values only: the colour residual of each view of each point, which are values per observation |
| Live Evaluation (1) | an op with values only, run quietly: one bench track evaluated against its current inputs |
| Camera Model Proposal (1) | not an op of its own: Switch Camera Model, run quietly, with its `Replaces` output held by the open proposal as a preview rather than pushed. Its job is the switch of the proposal's camera and, while the preview is asked for, the retriangulation of the camera's tracks; Apply runs the same switch and retriangulation as the Switch Camera Model task, which pushes the version. So a run needs one more argument besides quiet: whether its `Replaces` output is installed or kept as a preview |
| Open, Load Demo Data (2) | ops with a `New` reconstruction output: Open with the paths of the files as its param, Load Demo Data with the number of points its dialog asks for, from which it writes the demo workspace in a temporary directory and opens it. Opening a file and then running a pipeline on it is then one pipeline |
| Track Table Columns, Track Table Reference Picks, Build Mipmaps (3) | **internal ops**: they implement `DynOp` and run through the same queues, but are registered as internal, hidden from MCP, Python and the menus. A registration test checks that every internal op is run only quietly |

## Pipelines

A pipeline is data:

```json
{
  "steps": [
    { "op": "to_embedded_patches", "params": {}, "enabled": true },
    { "op": "refine_all_normals",
      "params": { "normal": { "op": "masked_plane_normal", "params": {} } },
      "enabled": true }
  ]
}
```

It is checked before it runs, against the requires and produces facts and the
ports' object types, and run with a shared context, such as the photograph cache that
`apply_transforms` already shares between `xform` steps. A linear `sfm xform`
chain is the case where each step's `Replaces` output feeds the input of the
same name in the next step.

A step's param can be a reference to an earlier step's value instead of a
literal, written `{ "from": "<step>.<value>" }`, where a step is named by an
`id` of its own. The static check confirms that the value exists, that its
field type, unit, quantity and frame fit the field, and that a value that can be null is
bound only where the field accepts null or the binding gives a fallback
([A bound value that is missing](#a-bound-value-that-is-missing)). A
per-element value can bind as a selection: the points whose per-point value
is above a bound, for example. In this example the
second step refines the normals of the points the first step's bundle
adjustment left with a residual over 2 pixels:

```json
{
  "steps": [
    { "id": "adjust", "op": "bundle_adjust", "params": {}, "enabled": true },
    { "op": "refine_all_normals",
      "params": {
        "point_indexes": { "from": "adjust.residual", "above": 2.0 },
        "normal": { "op": "masked_plane_normal", "params": {} }
      },
      "enabled": true }
  ]
}
```

Bundle adjustment has no per-point residual value today; it is named here as
the value the example needs.

The pipeline runner resolves a binding to a plain value just before the step
runs, for every surface that runs a pipeline. An op's `*Options` struct holds
plain values only, never a reference to another step, so an op is a function
of its inputs and its params, is tested by calling it with values, and is
called the same way whether or not its params came from a pipeline.

Pipelines would be used by `sfm xform`, by a possible MCP `run_pipeline` tool,
and by a viewer *Copy as pipeline* on the Action Log, which writes the edits
of a run of versions as a pipeline, in the shape of a run's record
([The run's record as JSON](#the-runs-record-as-json)). That last overlaps with
[session-recording.md](session-recording.md), whose records store the
operation each edit resolved to and its parameters; an op id and its params
value are that record's natural form.

### Binding an input to an output

A step's input port can be bound to an output of an earlier step, by that step's
`id` and the port's name, in `inputs` beside `params`:

```json
{
  "steps": [
    { "id": "extract", "op": "extract_mesh", "params": {}, "enabled": true },
    { "op": "decimate_mesh",
      "inputs": { "mesh": { "from": "extract.mesh" } },
      "params": { "target_faces": 20000 },
      "enabled": true }
  ]
}
```

The two ops are the imagined ones of [Two worked
examples](#two-worked-examples). A name in `inputs` is an output port and a name
in `params` is a value, so the two cannot be confused where a step has both of
one name. A param never holds an object. The check before the run confirms that
the port exists and that its object type is the input's. A `Replaces` output
that is unchanged gives the later step the object the earlier one was given.

An input that is not bound takes the newest version of the object the linear
chain carries under that name: a step that wrote no reconstruction leaves the chain's
reconstruction as it was for the next step. Any other object a step makes, a
`New` output or a next version of one, has to be bound, or written to a
destination. One that is neither is refused before the run, as on
the command line ([Several outputs on each
surface](#several-outputs-on-each-surface)). So the example needs a destination
for the `mesh` of its second step. Where a pipeline states one is open
([Open questions](#open-questions)).

### What a step records about its params

Each step's resolved params record, for every key, its value and its source:

- **literal**: given in the pipeline, by a flag or in a property sheet;
- **from**: bound to an earlier step's value, with that step's `id`, the
  value's name and the value it had in this run;
- **default**: left out, so the op's default.

A step's narrative names the source of a bound value, as
`(from calibrate, options.sampler)`. A binding with a fallback records which
of the two the step took. Object state an op reads from its input
is not a param and has no entry here: the op's values and narrative say where
it came from ([Where a figure came from](#where-a-figure-came-from)).

### A bound value that is missing

The static check confirms that a bound value is one the earlier op declares,
that its field type, unit, quantity and frame fit the field
([Field types](#field-types)), and that
it can be null only where the field accepts null. A value the values schema
marks optional, such as the calibration's `colour_test`, which is null where
the calibration read no test, and any value reached through it, binds to a
field that is itself optional, or to a required field only where the binding
gives a fallback:

```json
{ "from": "calibrate.colour_test.options.texel_quantile", "default": 0.9973 }
```

Without the fallback, a binding of that value to Clear Inconsistent Colour's
`texel_quantile`, a required field, is refused before the run, and no
photograph is read:

```
Error: step 2 (clear_inconsistent_colour): 'texel_quantile' is bound to calibrate.colour_test.options.texel_quantile, which is null where the calibration reads no colour test; give the binding a "default", or bind it to an optional field
```

The run checks the values each step produced against its values schema
before a later step reads them. That keeps an error at run time for what the
static check cannot see: an earlier step that took another path than its
schema states, and left out a value the schema says it always produces. A
binding to such a value is an error when the step that binds it is about to
run, and nothing is written. It is a fault in the earlier op, reported as an
error rather than a panic.

A value that is present is checked against the field's schema as a literal
is, so a value of the wrong field type or out of the field's range is refused as a
literal would be.

### The run's record as JSON

A run's record and a pipeline have one shape. The record is the pipeline that
ran, with each step's op id, its `id` where it has one, its `inputs` where it
binds any, its `params` as the pipeline gave them (literals and bindings, with
a key left out still left out) and `enabled`, and beside them, for each step
that ran:

- `outputs`: for each output port, whether it is unchanged, next or new, and the
  file it was written to where it was;
- `resolved_params`: each key's value in this run and its source
  ([What a step records about its params](#what-a-step-records-about-its-params));
- `values`: the step's values as the dynamic value, with per-element values
  as lists.

A runner reads only the pipeline's own fields, so a run's record can be run
again as a pipeline. Each param is then taken as its source says: a literal
as written, a binding resolved again from the new run's earlier step, a key
left out at the op's default. The recorded values are what the first run
found, to compare with the new run's. The viewer's *Copy as pipeline* writes
the same shape for a run of versions, with each version's values from its
Action Log entry.

`sfm xform --json PATH`, given once outside the chain of steps, is the
command line's way to write it: one JSON object holding the record, with
`input`, the input path as given, and `output`, the output path written,
beside `steps`, one entry per step in order. The steps are a list rather
than an object keyed by op because a chain can run one op twice. The file is
written after the output `.sfmr` is saved, so it describes a file that
exists; a run that fails or is interrupted writes none. The console output
does not change.

## Scope

- **First**: transforms from a reconstruction to a reconstruction, with their
  reports. These are the viewer edits in [gui/edits/](../gui/edits/README.md)
  and the `sfm xform` steps, which overlap.
- **Then**: analyses, whose outputs are values ([Values](#values)).
- **With the background queue's refactor**: every task the viewer's
  background queues run
  ([The viewer's background operations become ops](#the-viewers-background-operations-become-ops)).
  That brings in the viewer's internal tasks as internal ops.
- **With the first op that needs each**: outputs of other object types, element
  types other than points, and an undo step that spans nodes. The general output
  shape comes before them, with the background queue's refactor
  ([Migration plan](#migration-plan)).
- **Not ops**: the MCP tools that control the viewer itself (the camera, the
  selection, screenshots, the layout).
- **Later**: the other workspace steps (`sfm match`, `sfm solve`, and the
  `sfm sift` command), whose inputs and outputs are files in a workspace.

## Open questions

- **How the CLI spells a binding.** An op choice and its settings are the text
  form `[OP][,KEY=VALUE]...` ([params.md](../params.md#the-text-form)), which
  sets every param. How a pair says that its value comes from an earlier step
  is open: one option is `KEY=@STEP.FIELD`, a
  shorthand that compiles to `{ "from": "STEP.FIELD" }`, with `STEP` the
  earlier step's `id`. A field whose field type is `Path` takes no `@`
  value ([Paths](#paths)), so that no path that works today stops working.
  A string field that starts with `@` needs a rule as well; `"@…"`, the JSON
  spelling the text form already reads, is one.
- **Staleness of measured object state.** How an op knows that object state
  derived from a measurement, such as the stored colour test, still
  describes its input, and what an op that changes the input does with it:
  declared effects, a fingerprint checked where the state is used (with
  content hashes or generation counters as the fingerprint), always
  clearing, or a combination
  ([Staleness of measured object state](#staleness-of-measured-object-state)).
  For the colour test the draft leans to recording the image file hashes of
  the images the null was read from and comparing them where the test is
  used, which settles a removal of images (`subset_by_image_indices`); the
  general rule is not decided.
- **Versions in the viewer.** Whether a pipeline pushes one version per step
  (leaning yes, with one Action Log entry grouping them) or one version for
  the whole run.
- **The pipeline file.** Whether a saved pipeline is a file format under
  [formats/format-versions.md](../formats/format-versions.md), or plain JSON
  until its shape settles.
- **How one Undo takes back a run of several nodes.** Per-node histories with
  runs that span them, one history for the scene, or per-node histories as they
  are ([One run is one undo step](#one-run-is-one-undo-step)). The draft leans
  to the first. With it go what Undo does where a node of the run has been
  edited since, where the Undo and Redo of a run that only added a node are
  asked for, and whether Open can then be undone.
- **Create Track at Pixel's two versions.** It puts the track on the bench as
  one version and commits it as a second, so that one Undo takes back the point
  and leaves the track on the bench ([gui/bench.md](../gui/bench.md) § "Create
  Track Here"). As one op with two outputs it would make one version, as Find
  Nearby Tracks does. Whether it does, or stays two runs, a build and a commit,
  is the maintainer's call.
- **Elements made from several.** Whether an index map stays one-to-one, so that
  an op that merges two elements says which one survives, as proposed, or can
  lead several indexes to one, which needs a rule for `inverse` ([Two worked
  examples](#two-worked-examples)).
- **Observations as elements.** Whether an observation of a reconstruction is an
  element type, named by its point and its place in the track, or a value per
  observation stays inside a value per point.
- **Links between the objects of a run.** Whether a value may hold references to
  elements of an input, with the version the run read, and how the viewer learns
  which input a new object shares its frame with
  ([Two worked examples](#two-worked-examples)).
- **Destinations of outputs.** How `sfm xform` spells the file each
  output beyond its reconstruction goes to, and whether a pipeline states it in
  the step or is given it when it is run, as it is given its input. A run's
  record can be run again only with the same destinations or new ones. Each object type written this way
  also needs a file format, and none is chosen for a mesh.
- **Python's result.** Whether `OpRun` keeps `reconstruction`, `changed` and
  `map` beside `outputs`. Removing them breaks scripts, so it is decided with
  the first op that has other outputs, not now ([Several outputs on each
  surface](#several-outputs-on-each-surface)).
- **Colouring the 3D view by a per-point value.** It would reverse the
  non-goal in [gui/point-cloud-rendering.md](../gui/point-cloud-rendering.md)
  § "Non-goals", which keeps the cloud's own colours and filters it through
  the Track Table's query instead. Whether op values change that is the
  maintainer's call.
- **Images as a port**: whether an owned `ImageSet` is worth its memory
  against each op reading through the photograph cache.
  [workspace-cache.md](workspace-cache.md) proposes the second, with one cache
  for a workspace's photographs and SIFT index.
- **The frame of a geometric field type.** Whether every geometric field
  type carries a frame, or the frame is optional and a field without one
  binds to any frame ([Geometric field types](#geometric-field-types)).
- **Euler angles in the viewer.** Whether the viewer shows a rotation as
  Euler angles for entry and display only, never storing them or sending
  them on the wire, as proposed, and in which axis order.
- **A similarity's scale.** Whether the `Similarity` field type refuses a
  scale that is zero or negative. Today `Se3Transform::new` takes any scale
  and `Se3Transform::inverse` refuses only a zero one, while `sfm xform
  --scale` refuses a factor that is not positive (`ScaleTransform` in
  [`xform/_scale.py`](../../src/sfmtool/xform/_scale.py)) and the wire's
  `set_reconstruction_transform` refuses a scale that is not positive and
  finite.
- **Relative paths outside a workspace.** What a pipeline file run outside
  any workspace takes a relative `Input` or `Output` path against
  ([Paths](#paths)).
- **How the viewer presents its operations.** The reconstruction row's context
  menu holds nearly every operation on a whole reconstruction and is about 700
  points high, so it is already higher than a small window. Each further op
  adds an entry. The maintainer wants a deeper study of this later: menus,
  submenus, a search over the operations, and groupings by task. Until then the
  simplest form that works is used: one entry per op, which opens its settings
  dialog ([ops.md](../ops.md#the-surfaces)).

## Evaluation of the first op family

This evaluation, step 3 of the [migration plan](#migration-plan), describes the
code of 2026-12-23. It covers the normal family with Track View's settings dialog
(PR #1852), and Expand All Track Views, an op from the start and not in the
family: the op (PR #1849), its Python and `sfm xform` surfaces (PR #1851) and
the viewer and MCP surfaces that follow them.

**In short**: describing settings once works on every surface, and should be
used for the next ops as it is. Running an op is not shared, so the next step is
one run path that every surface calls, before the background queues.

### Settings and the property sheet

One `*Options` struct per op gives the names, types, defaults, ranges, tooltips
and help, the refusals that name a setting by its path, the MCP schema and
parse, the Python dict, the text form and the property sheet.

The best test was PR #1840, which cut the settings of Masked Plane from 227 to
5 and of Grown Plane from 112 to 1. Outside tests, MCP changed only in
descriptions and examples, `src/sfmtool` in help text and one caller, and the
rest of the viewer by 10 lines added. The large change, 68 lines added and 675
removed, was in the bindings of the single steps, such as
`sfmtool.bench.grown_plane_normal`, which do not use the schema.

Exposing a setting costs nothing, so nobody chooses: 176 of Masked Plane's 227
were two copies of the 88 of the bench's `fit` group. Which settings an op
exposes has to be decided before it goes on a surface.
The sheet needed no change for a second op, but each op's dialog still writes
its own window, `Run`, `Cancel` and problem text around it.

### Running an op

No surface calls `DynOp::check` or `DynOp::run`. `RefineAllNormals` is run only
by the tests of `sfmtool-ops`: the viewer's job and the Python binding, and
`sfm xform` through the binding, call core's `refine_normals_by`. Expand All
Track Views runs through the typed `Op::run`, and the code around it is about
380 lines for Python and `sfm xform` and about 760 for the viewer and MCP,
without tests. What a surface writes for each op:

| Surface | Written by hand for each op |
|---|---|
| Viewer | the refusal, the start function, and the job: decode the photographs, fold in pending edits, chain the `PointMap`, tell a cancel from a failure, decide whether a version is pushed, the label and the sentence; the `background::Operation` constant; the menu entry and its dispatch |
| MCP | the `Command` variant, its dispatch arm and start function, three `match` arms in `logged.rs`, the parse arm and the catalog entry |
| Python | a binding file, with a parser of the text form, a help function and an id constant; a row in the `kernel_err` table |
| `sfm xform` | the transform class, the parser function, the option, and a branch of `--op-help`, which picks the help function by the op's id |

The values are mostly not read. The counts of `RefineNormalsReport` are methods
and so are not among its values, and its binding writes its dict by hand. The
sentence about a run is written up to three times, in core, the viewer and `sfm
xform`, and the MCP reply gives the viewer's and none of the values.

### What the `Op` trait lacks

Part 1 of [step 4](#migration-plan) has since built all seven
([ops.md](../ops.md#why-it-is-shaped-this-way)). The list describes the trait
as it was evaluated.

1. **The index map** from the input's points to the output's, which the viewer
   carries the selection and point ids through. Both reconstruction ops fold
   pending edits in and drop the map of the fold.
2. **"Nothing changed."** An op returns an output either way. Expand All Track
   Views and Prune Covered Observations push no version then.
3. **What the run reads besides its ports.** Nothing says whether an op reads the
   decoded images of `OpContext`, or which: Refine All Normals needs those some
   point observes, Expand All Track Views all of them.
4. **A check of the settings alone**, for a command line, which refuses them
   before it loads a reconstruction. PR #1851 gives its op one of its own.
5. **A check of the input.** The checks of both reconstruction ops leave out what
   their runs refuse (no inline keypoints, patch frames or posed image), and the
   viewer asks these in a gate of its own.
6. **The sentence** that says what a run did, and the version's label.
7. **A cancel told from a failure.** `OpError` holds a cancel inside each op's
   own error (`OpError::Normal(NormalError::Cancelled)`), so a caller of
   `DynOp` would have to know every op's error to log the two differently.

### Registration tests

`the_registry_lists_every_op_and_the_family_s_members` and two tests of the
texts, in `sfmtool-ops`, check every registered op. The tests of the surfaces
check only that each member of the family is in the two MCP tools, has a
background operation and was in Python's `NORMAL_OPS`, since removed: PR #1849
registered an op that was on no surface, and no test objected. Missing are the
test the draft proposes ([The `Op` trait](#the-op-trait)), that each op is on
each surface or states why not, and one that each surface offers every setting.

### The next op: Prune Covered Observations

`sfmtool-params`, its derive, `sfmtool-ops` and the sheet's renderer are about
9,000 lines without tests, for five ops, so the design pays only as more ops use
it. Prune Covered Observations
([core/reconstruction/prune-covered-observations.md](../core/reconstruction/prune-covered-observations.md))
needs every item above, item 3 with the answer "none". Before step 4 its
settings were written by hand in the Python signature, the `xform` parser's
keys, transform class and help, and the MCP catalog and parse, the two in MCP
left out `min_observations`, and the viewer's one entry ran the defaults only.

| Candidate | Settings | Photographs | Index map | Why not first |
|---|---|---|---|---|
| Prune Covered Observations | 4 numbers | no | drops points | |
| Clear Inconsistent Colour | 9, of which the viewer and MCP offer none | yes | drops points | the same needs, with photographs and a stored measurement whose staleness is open |
| Retriangulate All Points | rules, and a fit that is a choice | no | the fold only | on neither Python nor `sfm xform`; the viewer reads its report to select points |
| Bundle Adjust | nested, with lists per camera | no | the fold only | its settings depend on the cameras of the input, which the schema cannot say |

### Settled choices

Part 1 of step 4 built these, except where an entry says otherwise, and [ops.md](../ops.md#why-it-is-shaped-this-way)
gives the reasons:

- **Where the index map lives, and how a run says it changed nothing**: both in
  the output, whose variants are "unchanged" and the next value. The next value
  has the map from the input's points to its own, the fold of pending edits
  included. "Unchanged" needs none, since the input stands with its indexes as
  they were.
- **What a run returns for an input with pending edits**, decided by the
  maintainer: "if an op applies the edits to make a straight reconstruction, it
  should return that instead of the original with edits. I.e. a whole-reconstruction
  op always returns a result with no edits, even if it didn't modify the input
  data". So a run that changes nothing gives the fold as the next value, with the
  fold's map, and "unchanged" is the answer only where there was nothing to fold in.
  Built for every op; `DynOp::run` refuses the output of an op that breaks it, and
  the contract test goes through the registry
  ([ops.md](../ops.md#why-it-is-shaped-this-way)). The viewer's older edits that push
  no version where they change nothing leave the edits pending until step 7 makes
  them ops.
- **Which field type marks a value per point, and what its indexes name**,
  decided by the maintainer: `PerPoint<T>`, now one case of `PerElement`, is a field type
  of the values schema,
  which a surface treats by the schema and not by an op's field names. Its
  indexes name the points of the reconstruction the run returned, which for a run
  that says "unchanged" is the input itself. Built in step 5, and for images and cameras
  in step 6 ([params.md](../params.md#a-value-per-element)).
- **How an op reports on elements that it removed**, decided by the maintainer:
  the records are kept. A value keyed to elements can declare that its indexes name
  the input as it was given, instead of the version the run returned. The viewer
  keeps those records with the version, and does not use them to select points in
  the result. Reporting only counts for removed elements was the alternative, and
  was turned down. Not built; the first op that needs it is Clear Inconsistent
  Colour ([Values keyed to an object's elements](#values-keyed-to-an-objects-elements)).
- **Every `sfm xform` option whose edit is an op is to run through `OpTransform`**,
  decided by the maintainer: `sfm xform` converts fully to the ops over time. Changed
  output lines, and changed descriptions in the output's record, are accepted as the
  cost of it. So the transforms of their own that `--to-patch-surfaces`,
  `--drop-patch-surfaces`, `--drop-colour-model`, `--fill-surface-gaps` and
  `--calibrate-colour-model` have are to go, one step at a time. Not built for these
  five.
- **Whether Refine All Normals says "unchanged"**, decided by the maintainer: it
  does, on every surface, where the run wrote no point.
  A run that turned no normal but discarded a measured patch surface wrote those
  points, so it makes a next version ([ops.md](../ops.md#the-ops)).
- **Whether a run that changes nothing makes a version in the viewer**, decided by
  the maintainer: it does, for every op, so that applying an op and undoing it is
  predictable. The version shares the reconstruction of the one before it, or has its
  pending edits merged, and its label says that nothing changed: it is the run's
  sentence, or, for the two calibrations of the colour model, whose sentences are too long
  for a label, the short label and a clause; a cancelled, failed or refused run makes none
  ([ops.md](../ops.md#the-surfaces)). The viewer's older edits, which do not go
  through `start_op`, push no version where they change nothing until step 7 makes
  them ops.
- **What MCP returns**: the sentence and the values that are not per point, with
  the count of entries of each that is, by its field type; and on request
  the entries of the points a call names, for the run that made a version, by the
  one tool `get_op_values` ([gui/mcp-server.md](../gui/mcp-server.md)). Built in
  step 5.
- **How a run gets the files it reads**: through the workspace's cache, which its
  context holds, and an op declares nothing of it
  ([ops.md](../ops.md#why-it-is-shaped-this-way)). The SIFT index is answered as the
  open index or as the reason there is none, and the op that reads it decides whether
  an absent index is refused,
  where the settings ask for it, or reported in the values. Expand All Track
  Views reports it, and asks its other source alone.
- **What `check` covers**: the settings alone (`check_params`), and the settings
  with the inputs, which refuses all that the run refuses without reading a
  file. The op gives the reason; a surface may add its own remedy.
- **How a cancel is told from a failure**: `OpError::Cancelled`.
- **Who writes the sentence**: the op (`Op::text`), with the version's label, to
  which the surface adds the name of the node.
- **Python's names**, decided by the maintainer: a generic `sfmtool.ops.run`,
  not also a method written for each op. Part 2 of step 4 built it
  ([ops.md](../ops.md#the-surfaces)) and removed
  `EditedReconstruction.prune_covered_observations`, which breaks scripts that
  call that method. The function takes an `EditedReconstruction`, since the
  binding of PR #1851 copies its `SfmrReconstruction` on each call. Each
  op that `run` can run is also a Python function of its own, such as
  `sfmtool.ops.prune_covered_observations(edited, ratio=3)`, made from the
  registry with the signature and the docstring its schema gives, and calling
  the code `run` calls (step 8, [ops.md](../ops.md#the-surfaces)).

### Open choices

- **Whether the Python package has type stubs.** The functions of the ops are
  made at import, so an editor or a type checker that reads the source does not
  see them, as it sees no binding of the extension. The package has no `.pyi`
  file and no `py.typed`, and no type checker runs in its environments or in CI.
  A `src/sfmtool/ops.pyi` generated from the registry would be the first stub.
  It would replace `ops.py` for a checker, so it would have to declare `run`,
  `OpRun` and the module's other names too, whose types no schema holds. And mypy
  reads an installed package's types only where it has a `py.typed`, which
  speaks for the whole package. So the choice is for the package: no
  stubs, stubs for all of the extension's modules with `py.typed`, or one for
  `ops` alone, which some editors read without the marker.

## Migration plan

One op at a time, each step leaving every surface working:

1. `sfmtool-params` with its derive and the property sheet model, the
   derive placed on the normal steps' `*Options` structs, and the glossary
   rows for **params (of an operation)** (see
   [`sfmtool-params`](#sfmtool-params-describing-settings)), for **field
   type** and **field type system**, what the schema says a param or value
   field holds and the rules that check a value against its field, with
   "Rust type" kept for the Rust type of a struct field
   ([Field types](#field-types)). The rows record *kind* as the word not to
   use for either, since the Action Log `Kind`, a tagged variant's `"kind"`
   tag and the glossary's measurement **kind** already use it. The step goes
   in three parts, all built: the crate and its derive with the glossary
   rows, the property sheet model ([params.md](../params.md)), and the derive
   on the normal steps' `*Options` structs and the bench's `FitOptions`. The **object type** row,
   what an object on a port is (`ObjectType`), with *kind* as the word not
   to use for it either, came with step 2, since nothing had that type
   before then.
2. The normal family and Refine All Normals end to end through every surface:
   the normal ops, `TrackNormal`, the op choice, `sfmtool-ops` with its
   registry, the generic MCP schema and parse for these ops, the Python
   binding, the `xform` step, and the viewer's first egui property sheet, in
   Track View for the normal buttons and in a Refine All Normals dialog.
   These are also the first values: the derive on `NormalReport` and
   `RefineNormalsReport`, the per-point turn as a `PerPoint` value, and one
   narrative in place of the three summary sentences. Built so far: the
   `Values` derive on both reports and every type inside
   them, the op choice field type with its schema, JSON Schema and sheet
   edits, and `sfmtool-ops` with `ObjectType`, ports, `Op`, `DynOp`, the
   registry, the `TrackNormal` family and its two ops, and Refine All
   Normals as an op ([ops.md](../ops.md)), with the glossary rows **op**,
   **object type**, **values**, **op family** and **op choice**; and the MCP
   schema and parse, the Python binding and the `xform` step for these ops,
   which take the op choice with every setting of each member, list the
   members with what each is good for and give a member's settings on request
   ([ops.md](../ops.md#the-surfaces)). The egui
   property sheet is built too
   ([gui/property-sheet.md](../gui/property-sheet.md)), in one dialog that
   Refine All Normals and Track View's normal entries both open. Left of this
   step: the narrative and the index map, which step 4 builds and step 5 gives
   to Refine All Normals; the masked plane's `warm_start` as an optional input
   port, in step 6 with the bench's tasks; the `PerPoint` value, which step 5
   built; the facts, which
   wait for pipelines; and the `ImageSet` port, unless the workspace cache, through
   which each run loads its photographs, replaces it
   ([workspace-cache.md § "Migration"](workspace-cache.md#migration)).
3. Evaluate the schema, the sheet and the registration tests on that one
   family before moving any further op. Done:
   [Evaluation of the first op family](#evaluation-of-the-first-op-family).
   The maintainer decided to add one new op before this evaluation, Expand All
   Track Views (`expand_all_track_views`, [ops.md](../ops.md)), the whole-reconstruction
   form of Track View's Geometry Search, which no surface had. It is built
   as an op from the start, in `sfmtool-ops` over the core function
   `bench::expand_track_views`
   ([core/bench/expand-track-views.md](../core/bench/expand-track-views.md)),
   with its params and values derived. It is on four surfaces, Python's
   `sfmtool.ops.run`, `sfm xform --expand-track-views`
   ([cli/reconstruction/xform/expand-track-views-command.md](../cli/reconstruction/xform/expand-track-views-command.md)),
   the viewer's `Expand All Track Views...` and the MCP tool
   `expand_all_track_views`
   ([gui/edits/expand-all-track-views.md](../gui/edits/expand-all-track-views.md)).
   In the viewer `start_op` runs it, and its
   version label and Action Log sentence are the op's. Its
   params hold one group of settings per source of views, each with its own
   switch: the geometry and the SIFT index.
4. One run path that a surface calls, and Prune Covered Observations on every
   surface through it, in three parts: the crate, then Python and `sfm xform`,
   then the viewer and MCP. Part 1 is built: the `Op` trait has the seven things
   [the evaluation](#what-the-op-trait-lacks) lists, the ops of that time
   implement them, and Prune Covered Observations is an op, with the schema of
   its settings and values on core's own structs. Part 2 is built: the Python
   module `sfmtool.ops`, whose `run` runs an op by its id where the op takes one
   reconstruction and reads no photograph, with its help and text form, and
   `sfm xform`'s `OpTransform`, which holds an op's id and settings, and its one
   `--op-help` for every op ([ops.md](../ops.md#the-surfaces)). Part 3 is built:
   the viewer's one `start_op`, which runs a `DynOp` in the present queues and
   holds, once, the gate, the map, the version, the cancel and the
   Action Log row (the fold of pending edits is the op's); MCP's one `Command`
   variant, `RunOp`, that every such op's tool parses to, with its schema and
   parse from the registry; and one settings dialog for any op, beside the one
   of the normal steps.
   The step is done, since each of these holds:
   - `PruneCoveredOptions` is the only place that states the four settings and
     their defaults, and MCP takes `min_observations`;
   - these are gone for this op: its own `Command` variant with its dispatch,
     `logged.rs` and parse arms, its start and job functions, its gate, two of
     its three sentences, its dict written field by field, and its `xform` key
     table and transform class;
   - the viewer's entry offers the settings, in the shared dialog;
   - the op adds nothing to a surface but its texts and examples, its place in
     the menu, its `sfm xform` option, and its `background::Operation` constant
     with the line of `Operation::of_op` that finds it, which step 6 has removed;
   - a test walks `registry::OPS` and finds each op on each surface, or a stated
     reason why it is not there;
   - a test runs the op through each surface and finds the same reconstruction, a
     run that changes nothing leaving it as it was, and a cancelled one reported as
     cancelled;
   - what each surface returns, prints and refuses is as before, apart from what
     the [settled](#settled-choices) and [open choices](#open-choices) change,
     which the PR lists.
5. Refine All Normals and Expand All Track Views moved onto the same path, which
   adds the photographs, in two parts: the crate, Python and `sfm xform`, then
   the viewer and MCP.

   Part 1 is built. The counts of `RefineNormalsReport` are values;
   `PhotographScope::images` lists the images whose photographs an op reads;
   `sfmtool.ops.run` reads those, through the caller's photograph cache or one of
   its own, under the run's `Progress`; and `--refine-normals` and
   `--expand-track-views` are `OpTransform` rows, as
   `--prune-covered-observations` is
   ([ops.md](../ops.md#the-surfaces)). The bindings, transform classes, parsers,
   help functions and sentences that Python and `sfm xform` had for the two are
   gone.

   Part 2 is built. The per-point statuses of
   the two reports are `PerPoint` values, and Refine All Normals says "unchanged"
   on every surface. `start_op` gives the run the cache of the node's workspace,
   through which the op reads the photographs and the SIFT index; the viewer's
   start function, job, gate and sentence of each of the two,
   the settings dialog of Expand All Track Views, for which the shared one serves,
   and their `Command` variants in MCP are gone; every run that finishes pushes a
   version; and what MCP returns of an op's values
   ([settled choices](#settled-choices)) is built. Refine All Normals keeps its
   submenu with an entry per member, and the dialog of the normal steps. The two
   MCP tools keep the descriptions written for them.

   The step is done, since no surface calls `refine_normals_by`
   for a whole reconstruction, the counts of `RefineNormalsReport` are values,
   and the binding, start function, job and sentences written by hand for each
   of the two are gone.
6. Move the viewer's background queues onto `DynOp`
   ([The viewer's background operations become ops](#the-viewers-background-operations-become-ops)).

   Its first part is built: the general output shape, `Replaced<T>` and the
   `OutputValue` of [What a run returns](#what-a-run-returns)
   ([ops.md](../ops.md#why-it-is-shaped-this-way)). It comes before the queues
   because constants of this step need it:
   Open and Load Demo Data make `New` reconstructions, and Find Nearby Tracks
   makes `New` tracks and replaces a reconstruction in one run. A
   reconstruction's maps hold the points alone in this part, and Python's `OpRun`
   did not change. `start_op` and `sfmtool.ops.run` answer an output that is not
   the next version of their reconstruction, or "unchanged", with an error that
   names the op and the port.

   The rest comes with the first op that needs it: the image and camera maps
   with the first op that renumbers images, and the
   undo step that spans nodes with the first op that replaces an object of one
   node and adds another node, which none of the constants does.

   Its second part is built: the queues, the Background Tasks panel, the lock and
   the cancel test work from one description of a task, `TaskDescription`, made from
   an op's declaration or, for a task that is not an op yet, from its `Operation`
   constant, and the constants of the six ops registered then are gone
   ([The struct's fields](#the-structs-fields)). The adapter is `From<Operation>` for
   that description, and not a `DynOp` that wraps the constant and its `Job`. A
   `DynOp` has params, ports and values, and gives its outputs from `run`, which can
   be called again; a constant has none of these, and a `Job` runs once, holds its
   inputs, and answers with a `Finished` of the viewer's own. Such a `DynOp` would
   state ports that its run does not have.

   The first three constants converted after that are Convert to Patch Surfaces, Drop
   Patch Surfaces and Drop Colour Model ([ops.md](../ops.md#the-ops)), which have no
   settings. Each refuses a reconstruction on which it has nothing to do, as the edit
   did, so none says "unchanged". Their `sfm xform` options still have transforms of
   their own, which are to go ([Settled choices](#settled-choices)). With `OpTransform`
   the options print other lines, refuse where there is nothing to drop, and
   `--drop-patch-surfaces` goes on where a photograph is missing.

   The fourth is Fill Surface Gaps. Its report lists the sites, each between two
   points, so the list is keyed to no element: it is a plain list marked `advanced`, of
   which a reply gives the count ([ops.md](../ops.md#the-surfaces)). Its
   `sfm xform` option still has a transform of its own, which is to go too. What
   `OpTransform` lacks for it is a place for the option's `report`, a file, and
   `colour_reading`, which is no setting of the op.

   The fifth is Calibrate Colour Model, the first op with values per image and per
   camera ([params.md § A value per element](../params.md#a-value-per-element)). Its
   figures do not say that a run changed nothing, so an op can write the text of such a
   run itself (`Op::unchanged_text`, [ops.md](../ops.md)). Its `sfm xform` option still
   has a transform of its own, which is to go too
   ([Settled choices](#settled-choices)). What `OpTransform` lacks for it is a choice
   between two ops: the option's `images=uncalibrated` runs Calibrate Images Not
   Calibrated.

   The sixth is Calibrate Images Not Calibrated, which shares its run and its error
   type with the fifth, and asks the checks of that before its own. Its edit refused a
   reconstruction whose every image is calibrated, and so does the op.

   Clear Inconsistent Colour stays a constant, since its report needs what the op layer
   does not have. It has values per image (`images`), which are a `PerElement`, and
   values keyed to the points and observations of the input (`points`, `observations`,
   `reference_changes`), which holds elements that the run removed. The declaration that a value's
   indexes name the input is decided and not built
   ([Values keyed to an object's elements](#values-keyed-to-an-objects-elements)).
   Until it is an op, a run of it that changes nothing pushes no version and leaves the pending edits
   of its node pending.

   Left of this step: the other 24 constants, converted one at a time, each with
   its job builder and the `Finished` variant that only it uses; the declaration of a
   kind for an op with values alone; a run whose output is kept as a preview; and
   internal ops. The adapter and `background::Operation` are removed with the last
   constant.
7. The rest of the ops, one at a time, each with its exposed settings chosen
   before it goes on a surface.
8. A Python function for each registered op, made from the registry
   ([Settled choices](#settled-choices)). Built for the ops that take one
   reconstruction and write its next version, which are those
   `sfmtool.ops.run` runs. An op that also takes a track, a normal step, gets one
   when `run` can take a track. Type stubs are an
   [open choice](#open-choices).
