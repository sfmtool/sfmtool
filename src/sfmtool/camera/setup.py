# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Camera model inference and descriptor wrapping for COLMAP database setup."""

from pathlib import Path

import numpy as np
import pycolmap

from .config import CameraConfigError, CameraConfigResolver
from .cameras import (
    _CAMERA_PARAM_NAMES,
    EQUIRECTANGULAR,
    FOCAL_PRINCIPAL_PARAM_NAMES,
    pycolmap_camera_to_intrinsics,
)

_ASPECT_RATIO_TOLERANCE = 1e-3


class IntrinsicsRefitError(ValueError):
    """`refit_intrinsics_to_model` refused to fit the camera it was given.

    A subclass of `ValueError`, so a caller that only reports a bad input can
    catch that; a caller that turns a refused fit into its own error catches
    this, and so does not mistake another `ValueError` raised on the way, such
    as a `UnicodeEncodeError` from printing the report, for a refused fit.
    """


def _wrap_descriptors(descriptors):
    """Wrap numpy descriptors as FeatureDescriptors for pycolmap 4.x."""
    if isinstance(descriptors, np.ndarray):
        return pycolmap.FeatureDescriptors(
            data=descriptors, type=pycolmap.FeatureExtractorType.SIFT
        )
    return descriptors


def _infer_camera(
    image_path: str | Path, camera_model: str | None = None
) -> pycolmap.Camera:
    """Infer a camera from an image, optionally overriding the camera model."""
    cam = pycolmap.infer_camera_from_image(str(image_path))
    if camera_model is not None:
        target_model = getattr(pycolmap.CameraModelId, camera_model.upper())
        # Build new params for the target model using the inferred focal length and principal point
        old_params = cam.params
        if cam.model.name in (
            "SIMPLE_PINHOLE",
            "SIMPLE_FISHEYE",
            "SIMPLE_RADIAL",
            "SIMPLE_RADIAL_FISHEYE",
        ):
            f, cx, cy = old_params[0], old_params[1], old_params[2]
            fx, fy = f, f
        else:
            fx, fy, cx, cy = old_params[0], old_params[1], old_params[2], old_params[3]

        # For fisheye models, use a more appropriate initial focal length.
        # The default EXIF-based estimate (1.2x image size) assumes rectilinear projection,
        # which is far too large for equidistant fisheye lenses.
        # A ~190 deg FOV equidistant fisheye has f ~ image_size / pi.
        if target_model.name in (
            "OPENCV_FISHEYE",
            "SIMPLE_FISHEYE",
            "FISHEYE",
            "SIMPLE_RADIAL_FISHEYE",
            "RADIAL_FISHEYE",
            "THIN_PRISM_FISHEYE",
            "RAD_TAN_THIN_PRISM_FISHEYE",
        ):
            fisheye_f = min(cam.width, cam.height) / 3.14159
            fx, fy = fisheye_f, fisheye_f

        new_cam = pycolmap.Camera()
        new_cam.model = target_model
        new_cam.width = cam.width
        new_cam.height = cam.height

        model_name = target_model.name
        if model_name in ("SIMPLE_RADIAL_FISHEYE", "SIMPLE_RADIAL"):
            new_cam.params = [fx, cx, cy, 0]
        elif model_name in ("RADIAL_FISHEYE", "RADIAL"):
            new_cam.params = [fx, cx, cy, 0, 0]
        elif model_name == "OPENCV_FISHEYE":
            new_cam.params = [fx, fy, cx, cy, 0, 0, 0, 0]
        elif model_name == "OPENCV":
            new_cam.params = [fx, fy, cx, cy, 0, 0, 0, 0]
        elif model_name in ("SIMPLE_PINHOLE", "SIMPLE_FISHEYE"):
            new_cam.params = [fx, cx, cy]
        elif model_name in ("PINHOLE", "FISHEYE"):
            new_cam.params = [fx, fy, cx, cy]
        elif model_name == "THIN_PRISM_FISHEYE":
            new_cam.params = [fx, fy, cx, cy, 0, 0, 0, 0, 0, 0, 0, 0]
        elif model_name == "RAD_TAN_THIN_PRISM_FISHEYE":
            new_cam.params = [fx, fy, cx, cy, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        elif model_name == "FULL_OPENCV":
            new_cam.params = [fx, fy, cx, cy, 0, 0, 0, 0, 0, 0, 0, 0]
        elif model_name == EQUIRECTANGULAR:
            # A full panorama, which its image size describes whole.
            new_cam.params = [cam.width, cam.height]
        else:
            raise ValueError(f"Unsupported camera model: {model_name}")

        cam = new_cam
    return cam


def _distortion_param_names(model: str) -> list[str]:
    """Return the distortion-parameter names for a camera model."""
    return [
        name
        for name in _CAMERA_PARAM_NAMES[model]
        if name not in FOCAL_PRINCIPAL_PARAM_NAMES
    ]


def _camera_config_intrinsics(model: str, width: int, height: int, parameters: dict):
    """The `CameraIntrinsics` of a camera block. A model the camera-model
    registry does not know, a parameter set other than the model's, or a value
    the model cannot use raises `CameraConfigError` with the binding's
    message."""
    from .._sfmtool.geometry import CameraIntrinsics

    try:
        return CameraIntrinsics(model, width, height, parameters)
    except ValueError as e:
        raise CameraConfigError(str(e)) from None


def build_intrinsics_from_camera_config(
    camera_config: dict | None,
    image_path: Path,
    camera_model_override: str | None,
):
    """Build a `CameraIntrinsics` for an image, honoring `camera_config`.

    Returns `(intrinsics, treat_as_prior)`. `treat_as_prior` is `True` only
    when the camera_config supplies a full calibration block (model + size +
    parameters); the caller should set `has_prior_focal_length=True` on the
    resulting `pycolmap.Camera`.

    Branches:

    - `camera_config is None` — fall back to EXIF inference (with optional
      `camera_model_override`).
    - `camera_config` has only `model` — same as None but use the file's
      model as the override.
    - `camera_config` has distortion-only `parameters` (no focal/principal)
      — infer focal+principal from EXIF, overlay distortion coefficients.
    - `camera_config` is `EQUIRECTANGULAR`, a full panorama with no parameters —
      the image size is the whole calibration. With `width + height`, it is
      the next branch's, so an image of another aspect ratio is refused;
      without them it is the model-only one.
    - `camera_config` has full `parameters + width + height` — build directly,
      scaling focal+principal if the actual image resolution differs from the
      calibration resolution (uniform scale only). Aspect-ratio mismatch
      raises `CameraConfigError`. The camera keeps the model the block names.
      A model the registry knows but sfmtool does not write to COLMAP, such
      as `SFMTOOL_PINHOLE`, raises `CameraConfigError` saying
      `--camera-model` can refit it.

    A camera the block describes that the camera-model registry refuses, such
    as one with a parameter its model does not have or a focal length that is
    not positive, raises `CameraConfigError` with the binding's message.
    """
    if camera_config is None:
        cam = _infer_camera(image_path, camera_model_override)
        return pycolmap_camera_to_intrinsics(cam), False

    model = camera_config["model"]
    parameters = camera_config.get("parameters")
    has_full_size = "width" in camera_config and "height" in camera_config

    has_focal_or_principal = False
    if parameters is not None:
        has_focal_or_principal = any(
            name in parameters for name in FOCAL_PRINCIPAL_PARAM_NAMES
        )

    # A full panorama has no parameters, so its block is whole once it states
    # its size, and model-only until then.
    is_panorama = model == EQUIRECTANGULAR
    if is_panorama:
        parameters = (parameters or {}) if has_full_size else (parameters or None)

    # Model-only branch
    if parameters is None:
        cam = _infer_camera(image_path, model)
        return pycolmap_camera_to_intrinsics(cam), False

    # Distortion-only branch
    if not has_focal_or_principal and not is_panorama:
        cam = _infer_camera(image_path, model)
        intrinsics = pycolmap_camera_to_intrinsics(cam)
        overlaid = dict(intrinsics.parameters)
        for name in _distortion_param_names(model):
            overlaid[name] = float(parameters.get(name, 0.0))
        return (
            _camera_config_intrinsics(
                model, intrinsics.width, intrinsics.height, overlaid
            ),
            False,
        )

    # Full-block branch — must include width and height (validated in load)
    if not has_full_size:
        raise CameraConfigError(
            "camera_config: 'width' and 'height' are required when "
            "'parameters' includes a focal length or principal point"
        )

    calib_w = int(camera_config["width"])
    calib_h = int(camera_config["height"])

    calibrated = _camera_config_intrinsics(model, calib_w, calib_h, parameters)
    if model not in _CAMERA_PARAM_NAMES:
        raise CameraConfigError(
            f"sfmtool cannot write camera model {model} to COLMAP; "
            "--camera-model can refit it to one that sfmtool can write"
        )

    actual_w, actual_h = _read_image_size(image_path)
    if (actual_w, actual_h) == (calib_w, calib_h):
        return calibrated, True

    actual_aspect = actual_w / actual_h
    calib_aspect = calib_w / calib_h
    if abs(actual_aspect - calib_aspect) >= _ASPECT_RATIO_TOLERANCE:
        raise CameraConfigError(
            f"camera_config aspect mismatch: actual {actual_w}x{actual_h} "
            f"(aspect {actual_aspect:.4f}) vs calibration "
            f"{calib_w}x{calib_h} (aspect {calib_aspect:.4f})"
        )
    scale = actual_w / calib_w
    scaled = dict(calibrated.parameters)
    for name in FOCAL_PRINCIPAL_PARAM_NAMES:
        if name in scaled:
            scaled[name] *= scale
    return _camera_config_intrinsics(model, actual_w, actual_h, scaled), True


def _read_image_size(image_path: Path) -> tuple[int, int]:
    """Return `(width, height)` of an image file in pixels.

    Reads only the image header — no pixel decode — via the Rust
    `image_dimensions` binding. The dimensions are the ones stored in the
    file; EXIF orientation is not applied, matching the rest of the
    intrinsics pipeline.
    """
    from .._sfmtool.fileio import image_dimensions

    try:
        width, height = image_dimensions(str(image_path))
    except Exception as e:
        raise CameraConfigError(f"Failed to read image: {image_path}: {e}") from None
    return int(width), int(height)


def refit_intrinsics_to_model(intrinsics, camera_model: str, camera_name: str):
    """Fit a camera of `camera_model` to `intrinsics`, as `--camera-model` asks.

    This is how `--camera-model` switches the model of intrinsics a `.camrig`
    or a `camera_config.json` supplies: the lens-only fit
    `CameraIntrinsics.refit`, whose principal point and image size are those of
    `intrinsics`. Prints one line naming `camera_name` (a phrase such as
    `the camera of shopA.camrig`), the two models and the fit's rms and max, then
    one line per term the target model cannot represent. A refused fit raises
    `IntrinsicsRefitError` naming `camera_name` and the reason; a fit to or from
    `EQUIRECTANGULAR` always is, since no lens model describes a full panorama.
    An `EQUIRECTANGULAR` camera asked for as `EQUIRECTANGULAR` comes back as it
    is, with no line printed.
    """
    target = camera_model.upper()
    source = intrinsics.model
    if source == target == EQUIRECTANGULAR:
        # A full panorama is the same camera at every size, so there is nothing
        # to fit.
        return intrinsics
    try:
        refit, report = intrinsics.refit(target)
    except ValueError as e:
        raise IntrinsicsRefitError(
            f"--camera-model {target}: cannot switch {camera_name} from "
            f"{source} to {target}: {e}"
        ) from None
    name = camera_name[:1].upper() + camera_name[1:]
    print(
        f"{name}: {source} -> {target}, fit over "
        f"θ ≤ {report['theta_fit_deg']:.1f}° ({report['theta_fit_source']}): "
        f"rms {report['rms_px']:.3f} px, max {report['max_px']:.3f} px"
    )
    for dropped in report["dropped"]:
        print(f"  {dropped}")
    return refit


def intrinsics_for_image(
    image_path: Path,
    camera_config_resolver: CameraConfigResolver | None,
    camera_model_override: str | None,
):
    """Resolve intrinsics for an image, consulting `camera_config.json`.

    `camera_config_resolver` may be `None` (no workspace), in which case the function
    behaves as if no camera_config exists. Returns `(intrinsics, prior_flag)`.

    With no `camera_config.json`, `camera_model_override` replaces the model
    EXIF inference would pick. When a `camera_config.json` resolves, the camera
    it describes is built first and then, given `camera_model_override`, refit
    to that model (`refit_intrinsics_to_model`); `prior_flag` is the file's.
    """
    camera_config: dict | None = None
    config_path = None
    if camera_config_resolver is not None:
        resolved = camera_config_resolver.resolve_for_image(Path(image_path))
        if resolved is not None:
            config_path, camera_config = resolved
    if camera_config is None:
        return build_intrinsics_from_camera_config(
            None, Path(image_path), camera_model_override
        )
    try:
        intrinsics, prior = build_intrinsics_from_camera_config(
            camera_config, Path(image_path), None
        )
    except CameraConfigError as e:
        raise CameraConfigError(f"{config_path}: {e}") from None
    if camera_model_override is not None:
        # The report line names the file by its path in the workspace, as
        # the `.camrig` lines do; a resolved file is always inside it.
        shown_path = config_path.relative_to(
            camera_config_resolver.workspace_dir
        ).as_posix()
        intrinsics = refit_intrinsics_to_model(
            intrinsics, camera_model_override, f"the camera of {shown_path}"
        )
    return intrinsics, prior
