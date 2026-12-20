# Findings: fix-1219-12-camera-model-field-doc

Findings made while correcting the documentation of the `model` field of a
`.camrig` camera and of a `camera_config.json`, on branch
`fix-1219-12-camera-model-field-doc`, outside that change.

## Hygiene

**A `.camrig` camera with a missing parameter or an unknown model is refused with an unhelpful message**
- Location: `build_intrinsics_from_camera_config` in `src/sfmtool/camera/setup.py` (its full-block and distortion-only branches), reached from `src/sfmtool/colmap/db_builders.py` for a single-sensor `.camrig` camera (`camrig_cameras[key].camera`) and a multi-sensor rig's pool camera (`rig_data["cameras"][...]`), and `_refit_camera` in `src/sfmtool/camrig/resolver.py`.
- Problem: neither the `.camrig` reader nor the solve path checks a pool camera against the camera-model registry before `build_intrinsics_from_camera_config` reads it, and that function reads the parameters by hand rather than through `CameraIntrinsics.from_dict`, which validates them. Called directly on such cameras (checked by running, not through a full `sfm solve`):
  - a `PINHOLE` camera with no `focal_length_y` raises a bare `KeyError: 'focal_length_y'`, which `sfm solve` reports as `Error: 'focal_length_y'`; `CameraIntrinsics.from_dict` gives `missing parameter 'focal_length_y' for camera model 'PINHOLE'`;
  - a camera whose model is not a model at all (`BOGUS`) is refused with `camera model BOGUS has no COLMAP representation; --camera-model can refit it to a COLMAP model`, but with `--camera-model` `_refit_camera` then fails in `CameraIntrinsics.from_dict` with `unknown camera model: BOGUS`, so the advice is wrong;
  - an `EQUIRECTANGULAR` camera with empty `parameters` takes the distortion-only branch and is refused by `_infer_camera` with `Unsupported camera model: EQUIRECTANGULAR`.

  No path panics (`sfm solve` wraps every exception in a `ClickException`), but the logic that validates a camera dict lives in Rust and is repeated here only partly ([STANDARDS.md § "Logic lives in Rust, not in Python wrappers"](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)).
- Proposed fix: build the full-block camera with `CameraIntrinsics.from_dict` (scaling its focal length and principal point afterwards), so a missing or unknown parameter and an unknown model raise the binding's message; say "has no COLMAP representation" only for a model the registry knows. Add tests for the three cases.
- Effort: small.
- Risk: low; error messages only, plus the full-block construction path that `tests/test_camera_config.py` covers.
