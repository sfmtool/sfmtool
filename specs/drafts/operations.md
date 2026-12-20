# Operations: one definition per primitive, on every surface

**Status:** Draft. New; would change
[gui/edits/README.md](../gui/edits/README.md),
[gui/mcp-server.md](../gui/mcp-server.md),
[gui/background-tasks.md](../gui/background-tasks.md),
[python-bindings.md](../python-bindings.md) and
the `xform` step specs such as
[cli/reconstruction/xform/refine-normals-command.md](../cli/reconstruction/xform/refine-normals-command.md).
Nothing in it is built. Agreed with the maintainer in conversation: an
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
glossary's `*Options` suffix for settings structs. Several names and details,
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
stated in all these places:

| Layer | Where | What it restates |
|-------|-------|------------------|
| Core | [`bench/refine_normals.rs`](../../crates/sfmtool-core/src/bench/refine_normals.rs) | `RefineNormalsOptions { step, point_indexes }`, the closed enum `RefineNormalsStep { GrownPlane, PairwiseFlow, MaskedPlane }` with its `fit()` and `check()`, `refine_normals(recon, images, pool, options, progress)`, and the summary sentence it reports as progress |
| Python binding | [`sfmtool-py/src/bench/refine_normals.rs`](../../crates/sfmtool-py/src/bench/refine_normals.rs) | `method` as a string (`"masked_plane"`, `"grown_plane"`, `"pairwise_flow"`, exported as `REFINE_NORMALS_METHODS`), about sixty keyword settings flattened from the steps' options structs, and the refusal of a keyword the chosen step does not take |
| `sfm xform` step | [`xform/_refine_normals.py`](../../src/sfmtool/xform/_refine_normals.py) | `RefineNormalsTransform(method, colour_reading)`, its `required_feature_source = "embedded_patches"` and `reads_photographs = True` attributes, its own patch-frame refusal, and `_summary`, a third summary sentence |
| `sfm xform` flags | [`xform/_arg_parser.py`](../../src/sfmtool/xform/_arg_parser.py) | `--refine-normals method=NAME,colour_reading=on`, the keys `_REFINE_NORMALS_KEYS` lists, and their refusals |
| `sfm xform` runner | [`xform/_apply.py`](../../src/sfmtool/xform/_apply.py) | `apply_transforms` reads the two attributes above: it checks `required_feature_source` against the current value before each step, and passes one shared photograph cache to every step with `reads_photographs` |
| Viewer operation | [`background/mod.rs`](../../crates/sfm-explorer/src/background/mod.rs) | `Operation::REFINE_ALL_NORMALS`: its name, cancellable, kind, queue and lock |
| Viewer edit | [`state/edits/refine_all_normals.rs`](../../crates/sfm-explorer/src/state/edits/refine_all_normals.rs) | a viewer enum `RefineAllNormalsStep` mapped onto core's, `refine_refusal`, `start_refine_all_normals`, `refine_all_normals_job` (decode the photographs, materialise the overlay, run, build the `PointMap` chain, the version label), and `refine_summary`, the Action Log's sentence |
| MCP catalog | [`mcp/tools/catalog/edit.rs`](../../crates/sfm-explorer/src/mcp/tools/catalog/edit.rs) | the `refine_all_normals` entry: a hand-written description and JSON schema with `reconstruction_label` and `method`, and its examples |
| MCP parse | [`mcp/tools.rs`](../../crates/sfm-explorer/src/mcp/tools.rs) | `"refine_all_normals" => Command::RefineAllNormals { .. }` and `refine_all_normals_step`, which maps `method` onto the viewer enum |
| MCP dispatch | [`mcp/mod.rs`](../../crates/sfm-explorer/src/mcp/mod.rs), [`mcp/edit.rs`](../../crates/sfm-explorer/src/mcp/edit.rs) | the `Command::RefineAllNormals` variant, its dispatch arm, and `edit::refine_all_normals`, which resolves the label and answers with a version or a background handle |
| MCP log | [`mcp/logged.rs`](../../crates/sfm-explorer/src/mcp/logged.rs) | three `match` arms: the wire name, the label the call targets, and the Action Log kind |
| Scene tree | [`scene_graph/menus.rs`](../../crates/sfm-explorer/src/scene_graph/menus.rs) | `show_refine_normals_entry`: the greyed entry with the refusal as its hover text, or a submenu of the three steps with a hover sentence for each |

Each surface exposes a different part of the settings:

- **Core** takes the whole of each step's options struct and `point_indexes`.
- **The Python binding** takes `method`, `point_indexes`, `colour_reading`
  and the Grown Plane and Pairwise Flow options flattened into one keyword
  list; the masked fit itself runs at its defaults.
- **`sfm xform`** takes `method` and `colour_reading` and nothing else.
- **MCP** takes `method` only.
- **The viewer** offers each step at its defaults, one submenu entry per step.

No viewer surface edits the settings of Refine All Normals or of the three
steps it can run. The only normal-step settings the viewer edits at all are
Track View's two boxes, *pieces per axis* and *piece overlap (%)*, which
*Finite Diff Normal* and *Grid Plane Normal* read
([`track_view/body/mod.rs`](../../crates/sfm-explorer/src/track_view/body/mod.rs)),
and those were written by hand for those two buttons.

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
struct, and no new settings struct is named `*Params`. Step 1 of the
[migration plan](#migration-plan) adds a glossary row for **params (of an
operation)** saying this, and reads the `*Options` row's "not `*Params`" as
being about struct suffixes.

```rust
/// How the grown plane normal runs (abridged; the attributes are examples).
#[derive(Debug, Clone, Params)]
pub struct GrownPlaneNormalOptions {
    /// Side of the first window, grid px, centred on the grid's centre
    /// sample, from 1 to 2048. 7.
    #[param(range = 1..=2048)]
    pub spot_window: u32,
    /// A weakest-direction `σ` above this, degrees, is reported as low
    /// confidence. 3.67.
    #[param(unit = "deg", range = 0.0..=90.0, advanced)]
    pub low_confidence_sigma_deg: f64,
    /// The reading the step ends with, and the reference-view rule's grazing
    /// gate and sampler (`localize`).
    #[param(group)]
    pub fit: FitOptions,
    // …
}
```

Field attributes include a range, a unit, a log scale, `advanced` (shown in
the sheet's collapsed section) and `skip` (not a setting, such as per-track
state). The kinds of field are:

- bool, integer, float, string, enum;
- a struct, shown as a group;
- an optional value and a list;
- a **tagged variant**: an enum whose variants carry their own fields, written
  as `{ "kind": …, …fields }`;
- an **op choice**, an op from a family together with that op's own settings
  ([Op families and op choice](#op-families-and-op-choice)).

The crate converts a settings value to and from a dynamic JSON-like value, so
a surface that speaks JSON (MCP, a pipeline file, Python dictionaries) needs no
code per op, and checks a value against the schema with messages that name the
field.

It also holds the **property sheet model**: rows, groups, the advanced
section, show-if conditions (a row shown only when another field has a given
value) and validation messages, built from a schema and a value, with edits
applied back to the value. The model knows nothing of egui. The first renderer
is an egui one in `sfm-explorer`; another (a web page, a terminal) could read
the same model later.

## Params and ports

An op has two kinds of argument, and they are kept apart.

- **Params** are settings: small values that can be written down, edited in a
  property sheet, serialised into a pipeline, and given defaults.
- **Ports** are the data the op reads and writes: a reconstruction, a track,
  a set of images. They are passed by reference and chosen (from the scene, by
  label, as a Python object, as an earlier step's output), never edited in a
  sheet.

`sfmtool-params` knows what kind an object is but nothing of what it holds:

```rust
#[non_exhaustive]
pub enum ObjectKind {
    Reconstruction,
    Track,
    ImageSet,
    TriangleMesh,
    CamRig,
    PatchFile,
    Report,
    // …
}

pub struct Port {
    pub name: &'static str,
    pub kind: ObjectKind,
    pub doc: &'static str,
    pub arity: Arity,   // One, Optional or Many
    pub role: PortRole, // outputs only; see below
}

pub struct ObjectValue {
    pub kind: ObjectKind,
    pub payload: Arc<dyn Any + Send + Sync>,
}
```

`ObjectKind` is a closed enum rather than a registry of strings because every
kind lives in this workspace, and a closed enum lets each surface match on it
exhaustively, so adding a kind shows every place that has to handle it. A
derive over an op's `Inputs` and `Outputs` structs lists its ports. The op's
typed wrapper downcasts the payloads, so a Rust caller passes and receives
typed values and never sees `Any`.

There is no triangle mesh type in the workspace today. `TriangleMesh` would
be the first kind added through this design rather than before it.

### Port roles

The viewer's edits assume that an edit takes the selected reconstruction and
returns its next version. An output port's **role** states what the output is,
so that a surface knows what to do with it:

- `Replaces(input)`: the output is the next version of the named input. The
  viewer pushes it as a version of that node, with its index map.
- `New`: a new object. The viewer adds a scene node for it.
- `Side`: a report, written to the Action Log or returned in the MCP reply.

## How each surface handles objects

Each surface implements one trait whose methods match on `ObjectKind`:

| Hook | Viewer | MCP | Python | Pipeline runner |
|------|--------|-----|--------|-----------------|
| choose an input | a scene picker, defaulting to the selection | a label argument | the Python object passed | a file path, or an earlier step's output |
| take an output | push a version, or add a node | reply with a handle and a summary | return the object | bind it to the next step, or write it |
| describe | the tree row and its tooltip | a JSON summary | `__repr__` | a log line |

These implementations live in crates that already depend on core (the viewer,
the bindings, the runner), so every dependency still points downward.

## Every kind is an edited object

A reconstruction already flows through the viewer as an edited value:
`EditedReconstruction` holds an immutable base behind an `Arc`, an overlay of
pending point edits, a materialisation that merges them into a new base, and a
`PointMap` saying where each index went
([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md),
[gui/document-model.md](../gui/document-model.md)). The draft proposes that
every object kind follows the same pattern. To join it a kind provides:

- an immutable base, shared by `Arc`;
- an overlay type for edits not yet merged, which may be empty for a kind that
  is only ever replaced whole;
- a materialisation that merges the overlay into a new base;
- an index map between two versions, which the surfaces use to carry a
  selection or a reference across an op.

The `Reconstruction` kind carries `EditedReconstruction`. When an op asks for
the base value, the runner materialises once and hands the same base to every
op that asks. Today each viewer job does that itself:
`refine_all_normals_job` calls `edited.materialize()` and chains the row map
in front of its own, as do the other bulk edits, and core's `refine_normals`
then wraps the value in a new `EditedReconstruction` of its own.

Open: what an index map means for a kind other than a reconstruction. For a
mesh it could map vertices and faces, or nothing; for an image set, image
indexes; for a track, observation indexes.

## Images as a port

The normal steps read photographs through `ProjectedImage<'a>`, which borrows
an image's camera, pose and `TiledPhotograph`. An `Arc<dyn Any>` payload cannot
hold a borrow, so a set of images cannot be passed as `ProjectedImage`s. The
approach to try is an `ImageSet` port whose object owns its decoded
photographs behind an `Arc`, from which an op borrows `ProjectedImage`s inside
`run`. The viewer's `DecodedViews::views` and Python's `ImagePyramidSet` are
the two places that already build such a set today.

This also makes it visible in a pipeline which steps read photographs, which
`reads_photographs` says in Python today. It is to be tried and evaluated, not
decided: an image set held for a whole pipeline costs memory that a step
reading its own photographs through the shared photograph cache does not.

## The `Op` trait

A new crate, `sfmtool-ops`, sits above core and defines:

```rust
pub trait Op {
    /// The op's name on the wire, in Python and on the command line.
    const ID: &'static str;
    type Params: Params;   // a core *Options struct
    type Inputs: Ports;
    type Outputs: Ports;
    type Report;

    fn meta() -> OpMeta;

    /// A cheap refusal, asked by menus every frame: no file reads.
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), Refusal>;

    fn run(
        inputs: Self::Inputs,
        params: &Self::Params,
        ctx: &OpContext,
        progress: &Progress<'_>,
    ) -> Result<(Self::Outputs, Self::Report), OpError>;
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
op's id and meta, the schema of its params and its lists of input and output
ports, and `check` and `run` that take the ports as `ObjectValue`s and the
params as the dynamic JSON-like value. It converts the params to and from
the typed `Params` and downcasts the ports to the op's `Inputs`, so a wrong
kind or a bad setting is an error, not a panic. Every surface and the
pipeline runner go through `DynOp`; a typed Rust caller calls the `Op`
directly.

The facts replace two hand-written checks: Python's `required_feature_source`
in `apply_transforms`, and the viewer's refusal gates such as `refine_refusal`
for the parts that are facts rather than state (a node being busy stays the
viewer's). They also let a pipeline be checked before it runs: a step whose
required fact no earlier step produces, and the input does not hold, is
refused before any photograph is read.

What each surface derives from the registry:

- **MCP**: each op's input schema and its parse into arguments. Tool names do
  not change. The examples in the catalog stay hand-written.
- **Python**: a generic binding, `sfmtool.ops.run(id, inputs, params)`, and
  generated stubs giving each op a typed function, so the logic stays in Rust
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

The bench has five normal steps with one signature. Four are in the submodules of
[`bench/normal.rs`](../../crates/sfmtool-core/src/bench/normal.rs)
(`grown_plane_normal`, `pairwise_flow_normal`, `masked_plane_normal`,
`grid_plane_normal`) and the fifth, `finite_difference_normal`, is in
`bench/normal.rs` itself. Each is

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
and Track View button, and all five belong to a **family**: an object-safe
trait, `TrackNormal`, which a configured op (an op together with its settings)
implements.

A parameter of kind **op choice** names a family and a default member. Its
value is `{ "op": "masked_plane_normal", "params": { … } }`. Refine All
Normals' options would hold `normal: OpChoice<dyn TrackNormal>` in place of
the closed `RefineNormalsStep`. The family's members are found in the
registry: its `DynOp` entries registered as members of the family, since
whether a type implements a trait cannot be asked at run time. The `op`
field names one by id, and that `DynOp` converts the `params` field to the
member's typed `Params` and builds the configured op, a `dyn TrackNormal`. The surfaces show the chosen op's own
settings:

- The property sheet shows a combo of the family's registered ops and the
  chosen op's sheet nested below it, and keeps each member's edited values
  when the person switches away and back.
- MCP's schema gets a `oneOf` keyed on `op`.
- Python takes a configured op object or a dictionary.

A new member then appears on every surface with no other change. Today
`RefineNormalsStep` has no `GridPlane` or `FiniteDifference` variant, so
Refine All Normals cannot run those two steps on any surface; as family
members they become available to it.

What has to move out of `RefineNormalsStep`'s `match` arms in
`refine_normals.rs`:

- **`RefineNormalsStep::fit()`**, which reads each step's `fit:
  FitOptions`. All five options structs have that field. It becomes a
  required `fit` group in every member's settings and a method of
  `TrackNormal`.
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
port kinds, and run with a shared context, such as the photograph cache that
`apply_transforms` already shares between `xform` steps. A linear `sfm xform`
chain is the case where each step's `Replaces` output feeds the input of the
same name in the next step.

Pipelines would be used by `sfm xform`, by a possible MCP `run_pipeline` tool,
and by a viewer *Copy as pipeline* on the Action Log, which writes the edits
of a run of versions as a pipeline. That last overlaps with
[session-recording.md](session-recording.md), whose records store the
operation each edit resolved to and its parameters; an op id and its params
value are that record's natural form.

## Scope

- **First**: transforms from a reconstruction to a reconstruction, with their
  reports. These are the viewer edits in [gui/edits/](../gui/edits/README.md)
  and the `sfm xform` steps, which overlap.
- **Then**: analyses, whose outputs are reports.
- **Not ops**: the MCP tools that control the viewer itself (the camera, the
  selection, screenshots, the layout).
- **Later**: workspace steps (`sfm sift`, `sfm match`, `sfm solve`), whose
  inputs and outputs are files in a workspace.

## Open questions

- **Wire names.** Today `method: "masked_plane"`; as op ids the names would
  be `masked_plane_normal` and so on. Either keep the old names as aliases
  for one release or switch at once, and record the choice in
  [GLOSSARY.md](../GLOSSARY.md).
- **`background::Operation`.** The viewer already has
  `background::Operation`, a kind of background task, which an `Op` would
  sit beside. Whether one of them is renamed, and the glossary entry that
  tells the two apart, are to be settled before code is written.
- **How the CLI spells an op choice.** Nested flags with `--param`, a call
  syntax such as `--refine-normals normal=masked_plane_normal(...)`, or
  settings only through a pipeline file. The maintainer leans to a pipeline
  file for settings and flags that name an op only.
- **Versions in the viewer.** Whether a pipeline pushes one version per step
  (leaning yes, with one Action Log entry grouping them) or one version for
  the whole run.
- **The pipeline file.** Whether a saved pipeline is a file format under
  [formats/format-versions.md](../formats/format-versions.md), or plain JSON
  until its shape settles.
- **Index maps** for kinds other than a reconstruction.
- **Images as a port**: whether an owned `ImageSet` is worth its memory
  against each op reading through the photograph cache.

## Migration plan

One op at a time, each step leaving every surface working:

1. `sfmtool-params` with its derive and the property sheet model, the
   derive placed on the normal steps' `*Options` structs, and the glossary
   row for **params (of an operation)** (see
   [`sfmtool-params`](#sfmtool-params-describing-settings)).
2. The normal family and Refine All Normals end to end through every surface:
   the five normal ops, `TrackNormal`, the op choice, `sfmtool-ops` with its
   registry, the generic MCP schema and parse for these ops, the Python
   binding, the `xform` step, and the viewer's first egui property sheet, in
   Track View for the normal buttons and in a Refine All Normals dialog.
3. Evaluate the schema, the sheet and the registration tests on that one
   family before moving any further op.
