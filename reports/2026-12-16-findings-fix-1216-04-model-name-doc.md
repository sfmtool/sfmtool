# Findings: fix-1216-04-model-name-doc

Findings made while correcting the doc comments of `model_name()`, on branch
`fix-1216-04-model-name-doc`, outside that change.

## Spec

**A `.camrig` camera's and a `camera_config.json` camera's `model` are documented as COLMAP model names**
- Location: `crates/sfmtool-camrig-format/src/types.rs` (the doc comment of `CamRigCamera::model`) and `specs/workspace/camera-config.md` § "The `camera_intrinsics` Block" (the `model` row).
- Problem: both say the field holds a "COLMAP camera model name", but `specs/formats/camrig-file-format.md` says a `.camrig` camera's `model` may also be one of sfmtool's own models such as `EQUIDISTANT_FISHEYE` or `EQUIRECTANGULAR`, and `build_intrinsics_from_camera_config` in `src/sfmtool/camera/setup.py` builds a camera from a `camera_config.json` with full parameters for a COLMAP model or `EQUIDISTANT_FISHEYE` (`{**_CAMERA_PARAM_NAMES, **_NATIVE_CAMERA_PARAM_NAMES}`). It is the same confusion `model_name()`'s doc comments carried.
- Proposed fix: say "camera model name" and name the models each accepts, as `camrig-file-format.md` does; confirm which models the `camera_config.json` paths without full parameters accept before writing that row.
- Effort: trivial.
- Risk: none; doc comment and spec only.
