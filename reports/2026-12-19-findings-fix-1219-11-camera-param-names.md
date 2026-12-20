# Findings from branch `fix-1219-11-camera-param-names`

Findings made while moving the Python camera parameter-name tables onto the
camera model registry's bindings, on branch
`fix-1219-11-camera-param-names`.

## Spec

**`sfmtool-colmap` keeps a second list of the COLMAP models' parameter names, and no test compares it with the registry's**

- **Location:** `crates/sfmtool-colmap/src/colmap_io/types.rs:146–302`
  (`CAMERA_MODELS`, `(model_id, model_name, num_params, param_names)` for the
  11 COLMAP models); `crates/sfmtool-core/src/camera/intrinsics/registry.rs`
  (`camera_models!`); `specs/core/camera/camera-model-registry.md`
  § "Out of scope".
- **Problem:** `camera_params_to_array` and the readers of `cameras.bin` map
  between COLMAP's positional parameter array and an `SfmrCamera`'s named
  parameters through the `param_names` column of `CAMERA_MODELS`, a
  hand-written copy of the parameter names the registry declares for the same
  11 models. All 11 agree with the registry today (compared by eye on this
  branch). `sfmtool-colmap` does not depend on `sfmtool-core`, so none of its
  tests compares them without a new dev-dependency, and no test elsewhere
  does: a search of `tests/` and `crates/sfmtool-colmap` finds no round trip
  through `write_colmap_binary` / `read_colmap_binary` for
  `THIN_PRISM_FISHEYE` or `RAD_TAN_THIN_PRISM_FISHEYE`, for example. A renamed field in the registry
  would rename the `.sfmr` key while COLMAP export kept the old name and failed
  with a missing-parameter error at run time. The registry spec's "Out of
  scope" describes `sfmtool-colmap`'s model-name mapping, but not this copy of
  the names.
- **Proposed fix:** a test in a crate or test suite that sees both, for
  example a Python test that builds a camera of each name in
  `sfmtool.fileio.COLMAP_CAMERA_MODEL_NAMES` from
  `sfmtool.geometry.camera_model_parameter_names()`, writes it with
  `write_colmap_binary` and reads it back equal; or a `#[cfg(test)]` test in
  `sfmtool-py` comparing `CAMERA_MODELS`' names (exposed by `sfmtool-colmap`)
  with `FIXED_ARITY_CAMERA_MODELS`; or a test in `sfmtool-colmap` with
  `sfmtool-core` as a dev-dependency, which `sfmtool-core` does not depend on
  in turn. Then name the copy in the spec's "Out of scope" with the test that
  ties it.
- **Effort:** small.
- **Risk:** low.
