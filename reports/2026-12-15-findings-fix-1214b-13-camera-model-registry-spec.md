# Findings: fix-1214b-13-camera-model-registry-spec

Findings made while correcting the camera model registry spec, on branch
`fix-1214b-13-camera-model-registry-spec`, outside that change.

## Spec

**`model_name()` is documented as returning "the COLMAP model name string"**
- Location: `crates/sfmtool-core/src/camera/intrinsics/registry.rs` (the doc comment of the generated `CameraModel::model_name`) and `crates/sfmtool-core/src/camera/intrinsics.rs` (`CameraIntrinsics::model_name`).
- Problem: both doc comments say the method returns "the COLMAP model name string", but it returns the `.sfmr` model name for every registered model, and four of them (`EQUIRECTANGULAR`, `EQUIDISTANT_FISHEYE`, `SFMTOOL_FISHEYE`, `SFMTOOL_PINHOLE`) have no COLMAP model of that name: `sfmtool-colmap` refuses `EQUIRECTANGULAR`, `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE` on write and writes `EQUIDISTANT_FISHEYE` as `SIMPLE_RADIAL_FISHEYE` (`specs/formats/colmap-interop.md` § "Camera models"). It is the same confusion the spec's "the parameter names are COLMAP's" carried, which this branch corrected in `specs/core/camera/camera-model-registry.md`.
- Proposed fix: say "the `.sfmr` model-name string" in both, the name `cameras/metadata.json.zst` stores and `specs/formats/sfmr-file-format.md` § "4. Cameras" lists.
- Effort: trivial.
- Risk: none; doc comments only.
