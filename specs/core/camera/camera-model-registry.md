# The camera model registry

## Purpose

sfmtool holds a camera's intrinsics (its projection model, image size, and
parameters such as focal length and distortion coefficients) in two forms. One
is a loosely-typed record, a model name and image size plus a map from parameter
name to value, which matches how cameras are stored in a `.sfmr` reconstruction
file and is what the file I/O crates read and write. The other holds the model
and its parameters in a closed Rust enum with one variant per camera model,
which the projection and distortion code computes with. This spec says why the
two are kept separate, and how the conversion between them is generated from a
single table of models that the compiler checks against the enum, so that a
model or parameter added on one side and not the other fails to build. The
table has two kinds of entry: a fixed-arity model, whose conversion is generated
from its field names, and a `custom` model, whose variable-length parameter list
has no field names to generate from, so its conversion is written by hand
(§ "The `custom` block").

## The two types

```
sfmtool-sfmr-format   SfmrCamera { model: String, width, height,
  (bottom)                         parameters: BTreeMap<String, f64>,
                                   per_image_adjustments, rolling_shutter_scanlines }
     ▲
     │ depends on
     │
sfmtool-core          CameraModel::Pinhole { focal_length_x: f64, … }   (16 variants)
```

`sfmtool-sfmr-format` does not depend on `sfmtool-core`. The dependency runs one
way and must stay that way.

**`SfmrCamera`** (`sfmtool-sfmr-format/src/types.rs`) is the **wire type**. It
is a stringly-typed bag because that is literally the shape of the
`cameras/metadata.json.zst` payload. Its parameter names are sfmtool's own
spelled-out names, not COLMAP's short ones: `focal_length_x` where COLMAP writes
`fx`. Its consumers are the I/O crates —
`sfmtool-sfmr-format`, `sfmtool-colmap`, `sfmtool-camrig-format` — which read
and write cameras without needing to know what a projection is.

**`CameraModel`** (`sfmtool-core/src/camera/intrinsics.rs`) is the
**computation type**. It is a closed enum so that every projection, Jacobian,
distortion and GPU-mesh code path is exhaustively matched by the compiler.

### Why they are not merged

- Pushing `CameraModel` down into `sfmtool-sfmr-format` inverts the layering:
  the bottom crate of the workspace would inherit the algorithm layer's
  dependencies, and `sfmtool-camrig-format` and `sfmtool-colmap` would gain a
  transitive dependency on geometry code they never call.
- Using `SfmrCamera` for computation loses exhaustiveness. Adding a variant
  would stop being a compile error and start being a runtime `KeyError`
  equivalent — `parameters["focal_length_x"]` in a hot loop.
- The map can carry a model this build does not know. That is what makes
  `TryFrom<&SfmrCamera>` fallible and `From<&CameraIntrinsics>` infallible, and
  it is a deliberate forward-compatibility property of the format: an unknown
  model is an error at the boundary, not a panic in a solver.

## The naming invariant

> For every fixed-arity camera model, the **struct field name is byte-identical
> to the serialized parameter name**.

`CameraModel::Pinhole { focal_length_x, … }` serializes as
`"focal_length_x"`, and nothing else. This holds for all 14 fixed-arity
variants without exception, in both directions.

The invariant is what makes the registry possible: the parameter-name strings
need not be written at all, because they are recoverable from the field
identifiers. The authoritative human-readable list of models and parameter
names remains the table in
[sfmr-file-format.md § "4. Cameras"](../../formats/sfmr-file-format.md#4-cameras-camerasmetadatajsonzst);
this spec governs how the code realizes it.

## The registry

The registry and both `SfmrCamera` conversions live in
[registry.rs](../../../crates/sfmtool-core/src/camera/intrinsics/registry.rs),
while the `CameraModel` enum and its accessors stay in
[intrinsics.rs](../../../crates/sfmtool-core/src/camera/intrinsics.rs); the tests
are in
[intrinsics/tests.rs](../../../crates/sfmtool-core/src/camera/intrinsics/tests.rs).
The registry declares every model once, in a `camera_models!` invocation with
two blocks:

```rust
camera_models! {
    fixed_arity {
        Pinhole => "PINHOLE" {
            focal_length_x, focal_length_y, principal_point_x, principal_point_y
        },
        …
    }
    custom {
        SfmtoolFisheye => "SFMTOOL_FISHEYE" as SFMTOOL_FISHEYE,
        SfmtoolPinhole => "SFMTOOL_PINHOLE" as SFMTOOL_PINHOLE,
    }
}
```

From that one table the macro generates:

- `CameraModel::model_name()` — over **all** variants, fixed and custom.
- `fixed_arity_params(&CameraModel) -> BTreeMap<String, f64>` — the write
  half, with `stringify!` supplying each key.
- `fixed_arity_param_names(&CameraModel) -> &'static [&'static str]` — the same
  keys in **declaration** order, which is what `CameraModel::parameter_names()`
  hands a parameter table. A `BTreeMap` can only offer lexicographic order,
  which separates related terms and sorts `bspline_c10` before `bspline_c2`.
- `fixed_arity_from_sfmr(&str, &BTreeMap<…>) -> Result<CameraModel, …>` — the
  read half, with the same `stringify!` supplying each lookup, and an
  `UnknownModel` error for any name not in the table.
- `FIXED_ARITY_CAMERA_MODELS: &[(&str, &[&str])]` — every fixed-arity model's
  name with its parameter names, models and names both in declaration order.
  It is public, re-exported as `sfmtool_core::camera::FIXED_ARITY_CAMERA_MODELS`,
  and is what the Python binding of § "Python" reads.
- `fixed_arity_model_by_name(&str) -> Option<(&'static str, &'static [&'static str])>`
  — a fixed-arity model's name and its parameter names in declaration order,
  looked up by model name before there is a camera of that model, and `None`
  for any other name, a custom model's included. Refitting a camera to a named
  model uses it to learn which parameters the target carries
  ([refit_intrinsics.rs](../../../crates/sfmtool-core/src/camera/refit_intrinsics.rs)).
- `MODEL_COUNT`, the number of registered models — test-only, since its whole
  job is letting the test corpus assert its own completeness.
- One `&'static str` constant per custom model, so its name is not respelled at
  the dispatch site.

For a fixed-arity model the serialized key is therefore **never written as a
string at all**. The name appears twice as an *identifier* — the enum's field
declaration and the registry entry — and those two are checked against each
other by the compiler (see the table below), so they cannot drift apart. The
`sfmtool` Python package holds no list of its own either: it reads the names
through the bindings of § "Python".

The conversions carry the model, the image size and the parameters, and
nothing else. `From<&CameraIntrinsics>` writes `per_image_adjustments` empty
and `rolling_shutter_scanlines` absent, and leaves out the intrinsics'
`rolling_shutter`; `TryFrom<&SfmrCamera>` ignores the two fields and reads
`rolling_shutter` as `None`. Those go with the per-image corrections of a
camera's images rather than with its model, so the reconstruction's own conversion
([conversion.rs](../../../crates/sfmtool-core/src/reconstruction/data/conversion.rs))
reads and writes them around the registry's.

`TryFrom<&SfmrCamera>` refuses a map that is not exactly its model's: a name
not in the table is `UnknownModel`, a key the model needs and the map lacks is
`MissingParameter`, a value the model cannot accept is `InvalidParameter`, as
is a `bspline_c*` key that is not one of a spline model's declared
coefficients, and any other key the model does not define is
`UnknownParameter`, checked against `CameraModel::parameter_names()` once the
model is read. A key the model does not define is refused rather than
dropped, so a camera is never read as something other than what its writer
meant. Every camera built from a map goes through this conversion: in the
`.sfmr` reader, COLMAP import, `CameraIntrinsics.from_dict` and the
`CameraIntrinsics` constructor in Python, and for the `.camrig` cameras a
solve uses, which the `.camrig` reader itself does not check.

### What the compiler enforces

Each of these mistakes fails the build:

| Mistake | Caught by |
|---|---|
| New variant not added to the registry | `model_name` and `fixed_arity_params` become non-exhaustive matches |
| Registry lists a field the variant does not have | unknown field in a struct pattern / expression |
| Registry omits a field the variant does have | `pattern does not mention field` / `missing field in initializer` |
| Read and write disagree about a name | not representable — both derive from the same identifier |

The last row is the reason the registry exists: two hand-written matches can
disagree about a key, and a camera would then write but not read back, which no
build would catch.

### The `custom` block

A model whose parameter list is **not** a fixed set of `f64` fields cannot be
derived from field identifiers and is registered as `custom`. It contributes
its name to `model_name()` and to `MODEL_COUNT`, but its serialization — and
its parameter-name list — is hand-written and intercepted at the top of each
conversion, before the fixed-arity path is reached. The generated code carries
an `unreachable!` arm for custom variants naming the interception, rather than
absorbing them into a `_` arm.

The two sfmtool spline models, `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`, are the
custom models today. Each carries a variable-length parameter list
(`bspline_c0..bspline_c{N−1}` behind a declared `bspline_coeff_count`) and a
read path that performs real validation — declared count against stray keys, the
`MIN_BSPLINE_COEFFS` floor, the domain end. They differ only in the name of that
domain end (`bspline_theta_max` against `bspline_rho_max`), so one `get_bspline`
helper takes the key as a parameter and serves both. That asymmetry is the
models' design, specified in
[../../formats/sfmtool-camera-models.md](../../formats/sfmtool-camera-models.md), and
must not be flattened into the table.

## Python

The bindings give Python the registry's names, so no module of the `sfmtool`
package keeps a table of parameter names:

- `sfmtool.geometry.camera_model_parameter_names()` returns a new dict from
  each fixed-arity model's name to a tuple of its parameter names, both in
  declaration order, read from `FIXED_ARITY_CAMERA_MODELS`
  ([camera_intrinsics.rs](../../../crates/sfmtool-py/src/geometry/camera_intrinsics.rs)).
  The custom models are not keys, since their names depend on a camera's
  coefficient count.
- `CameraIntrinsics.parameter_names` is a camera's names in declaration order,
  `CameraModel::parameter_names()`, the custom models' included. A table of a
  camera's parameters, such as `sfm inspect`'s, prints them in this order.
- `sfmtool.fileio.COLMAP_CAMERA_MODEL_NAMES` is the tuple of the COLMAP models
  that `sfmtool-colmap` translates, in the order of their COLMAP model IDs, and
  `COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES` is the tuple of the COLMAP models it
  refuses to read, in the same order
  ([colmap_binary.rs](../../../crates/sfmtool-py/src/fileio/colmap_binary.rs)).
  The registry does not say which of its models those are; that is the
  COLMAP interop layer's knowledge (§ "Out of scope").

[cameras.py](../../../src/sfmtool/camera/cameras.py) builds its tables from
these: `CAMERA_MODEL_NAMES`, the vocabulary of `--camera-model` on `solve`,
`match`, `to-colmap-db` and `camrig create`, is `COLMAP_CAMERA_MODEL_NAMES`;
the internal `_CAMERA_PARAM_NAMES` holds those models' rows of
`camera_model_parameter_names()`. The two spline models
are in neither, since sfmtool does not write them to COLMAP. The row of
`EQUIRECTANGULAR` is empty: the model has no parameters, and COLMAP's two for
it, `w` and `h`, are the camera's image size.

## Testing requirements

- **Round-trip, every model.** Each registered model round-trips
  `CameraIntrinsics → SfmrCamera → CameraIntrinsics` to an equal value, for
  intrinsics with no `rolling_shutter`, which the conversion leaves out.
- **The fixture list is complete.** The test corpus that drives the round-trip
  asserts its own length against `MODEL_COUNT`, and that the models in it are
  distinct. A new variant cannot be registered (which the compiler already
  forces) and then silently left untested.
- **Names are pinned.** A golden test asserts the exact model-name string and
  the exact sorted parameter-name set for every registered model. Deriving both
  directions from one identifier means a renamed field renames the on-disk key
  too, and every round-trip test would still pass — the same hazard, and the
  same remedy, as `entry_names_are_pinned` in the format crates.
- **`parameter_names()` is a permutation of the written keys**, for every
  registered model. The two are one list for a fixed-arity model, but the
  custom models' names are hand-written twice — once to serialize, once to
  order — and this is what holds those two copies together.
- **A key the model does not define is refused**, for every registered model:
  `try_from_refuses_a_parameter_the_model_does_not_define` adds one to each
  model's written map and expects `UnknownParameter`, or for `EQUIRECTANGULAR`,
  which defines none, `PanoramaParameter`, whose message says to give an empty
  map.
- **The Python names are the registry's.**
  [test_camera_model_parameter_names_rust_bindings.py](../../../tests/rust_bindings/geometry/test_camera_model_parameter_names_rust_bindings.py)
  pins `camera_model_parameter_names()` against the registry's table, models
  and names in declaration order, and checks that a camera's
  `parameter_names` is its model's row; the Rust test
  `fixed_arity_camera_models_list_each_fixed_arity_model_with_its_names`
  checks `FIXED_ARITY_CAMERA_MODELS` against `parameter_names()` for every
  model.
- **Custom-model validation** is unchanged and specified with the model, in
  [../../formats/sfmtool-camera-models.md](../../formats/sfmtool-camera-models.md).

## Out of scope

The COLMAP interop layer (`sfmtool-colmap`) keeps its own table of models: each
one's COLMAP model ID, and the refusal on write of every model the table does
not hold, `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`. That is a
translation between two external conventions, not a restatement of this one, and
it is specified in [colmap-interop.md § "Camera models"](../../formats/colmap-interop.md#camera-models).

The same crate also keeps a copy of the parameter names of the 14 COLMAP models
it translates: the `CAMERA_MODELS` table in
[types.rs](../../../crates/sfmtool-colmap/src/colmap_io/types.rs), which lists
each model's names in the order of COLMAP's positional parameter array, with
COLMAP's own `w` and `h` for `EQUIRECTANGULAR`. It is
written by hand because `sfmtool-colmap` does not depend on `sfmtool-core`, so
the compiler does not check it against the registry. Two tests in
[test_camera_model_parameter_names_rust_bindings.py](../../../tests/rust_bindings/geometry/test_camera_model_parameter_names_rust_bindings.py)
do, from Python, where both crates are loaded:

- `test_colmap_models_in_colmap_id_order` checks that the table's models are
  the registry's fixed-arity models.
- `test_colmap_parameter_array_is_in_the_registry_s_order` writes a camera of
  each of those models and reads the parameter array from the bytes of
  `cameras.bin`, so it fails when a name is added, removed, renamed or moved in
  one list and not the other.

A registry entry of one of those models therefore declares its parameters in
COLMAP's order.
