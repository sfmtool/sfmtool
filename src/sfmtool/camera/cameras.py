# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Camera conversion utilities for pycolmap interop."""

import numpy as np

from .._sfmtool.fileio import (
    COLMAP_CAMERA_MODEL_NAMES,
    COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES,
)
from .._sfmtool.geometry import camera_model_parameter_names

# Parameter names that represent focal length or principal point (as opposed
# to distortion coefficients). Used by callers that need to treat the two
# groups differently — e.g. resolution scaling, schema validation.
FOCAL_PRINCIPAL_PARAM_NAMES = frozenset(
    {
        "focal_length",
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
    }
)

# Each camera model's parameter names, in the order the camera model registry
# in the Rust core declares them, for the models whose parameter list is fixed.
_PARAMETER_NAMES = camera_model_parameter_names()

# Canonical COLMAP camera-model vocabulary accepted by the `--camera-model`
# flag of `solve`, `match`, `to-colmap-db` and `camrig create`: the COLMAP
# models `sfmtool-colmap` translates, in the order of their COLMAP model IDs.
CAMERA_MODEL_NAMES = COLMAP_CAMERA_MODEL_NAMES

# COLMAP's full 360° × 180° panorama. A camera of it has no parameters: COLMAP
# gives it two, `w` and `h`, and they are the camera's own image size.
EQUIRECTANGULAR = "EQUIRECTANGULAR"

# How far, in pixels, a COLMAP panorama's `w` and `h` may be from its image
# size, as the Rust COLMAP reader allows.
_PANORAMA_SIZE_TOLERANCE_PX = 0.01

# The parameter names of each COLMAP model.
_CAMERA_PARAM_NAMES = {model: _PARAMETER_NAMES[model] for model in CAMERA_MODEL_NAMES}

# What each value of COLMAP's positional parameter array is, per COLMAP model:
# the parameter names, but for the panorama.
_COLMAP_PARAM_NAMES = {**_CAMERA_PARAM_NAMES, EQUIRECTANGULAR: ("w", "h")}

# sfmtool's spline models: a distortion-free base (equidistant / pinhole) plus
# a monotone radial spline. No COLMAP model parameterizes the spline, and both
# are deliberately absent from CAMERA_MODEL_NAMES: they are produced by
# refinement, never user-specified. Beta: the parameterization may change,
# and a change comes with a new .sfmr version that `sfm ws upgrade` converts to.
SFMTOOL_FISHEYE = "SFMTOOL_FISHEYE"
SFMTOOL_PINHOLE = "SFMTOOL_PINHOLE"

# The spline models, as the pycolmap export shim tests them.
SFMTOOL_SPLINE_MODELS = (SFMTOOL_FISHEYE, SFMTOOL_PINHOLE)


# Each part of an image's intrinsic adjustment: the name a camera's
# `per_image_adjustments` lists it by, and the reconstruction's column of it.
_ADJUSTMENT_COLUMNS = (
    ("focal", "focal_adjustments"),
    ("principal_point", "principal_point_adjustments_xy"),
    ("radial_bspline", "radial_bspline_adjustments"),
    ("rolling_shutter", "rolling_shutter_rates_xyz"),
)

# The two parts only an `SFMTOOL_PINHOLE` camera's images carry, and how a
# message names each.
_LENS_CORRECTIONS = {
    "radial_bspline": "a radial correction (radial_bspline)",
    "rolling_shutter": "rolling-shutter rates (rolling_shutter)",
}


def _adjustment_masks(recon) -> dict[str, np.ndarray]:
    """Per part of the intrinsic adjustment, by its name in
    ``per_image_adjustments``, an ``(N,)`` bool array saying whether each image
    of ``recon`` has a non-zero value of it."""
    masks = {}
    for name, column in _ADJUSTMENT_COLUMNS:
        values = getattr(recon, column)
        if values is None:
            masks[name] = np.zeros(recon.image_count, dtype=bool)
        else:
            values = np.asarray(values)
            nonzero = values != 0.0
            masks[name] = nonzero if values.ndim == 1 else np.any(nonzero, axis=1)
    return masks


def _adjusted_image_mask(recon) -> np.ndarray:
    """Whether each image of ``recon`` has a non-zero intrinsic adjustment.

    An ``(N,)`` bool array: ``True`` where the image's intrinsics differ from
    its camera's (``recon.image_intrinsics(i)``) in its focal, its principal
    point, its radial correction or its rolling-shutter rates, ``False``
    where it is read through its camera exactly.
    """
    mask = np.zeros(recon.image_count, dtype=bool)
    for part in _adjustment_masks(recon).values():
        mask |= part
    return mask


def _adjusted_cameras(recon) -> list[int]:
    """The cameras of ``recon`` with a non-zero intrinsic adjustment on any of
    their images, in index order."""
    return sorted(_camera_adjustments(recon))


def _camera_adjustments(recon) -> dict[int, list[str]]:
    """Per camera of ``recon`` with a non-zero intrinsic adjustment on any of
    its images, the parts that are non-zero, named and ordered as
    ``per_image_adjustments`` names them.

    These are the values the images hold, for a caller whose output cannot hold
    them. A camera's ``per_image_adjustments`` flags are not read: the
    parameters a camera varies, flagged or held, are
    ``SfmrReconstruction.varied_image_adjustments``."""
    camera_indexes = np.asarray(recon.camera_indexes)
    adjusted: dict[int, list[str]] = {}
    for name, mask in _adjustment_masks(recon).items():
        for c in sorted({int(c) for c in camera_indexes[mask]}):
            adjusted.setdefault(c, []).append(name)
    return dict(sorted(adjusted.items()))


def _lens_corrected_cameras(recon) -> dict[int, list[str]]:
    """Per camera of ``recon`` whose images carry a non-zero radial correction
    or rolling-shutter rates, the names of those corrections."""
    return {
        c: [n for n in names if n in _LENS_CORRECTIONS]
        for c, names in _camera_adjustments(recon).items()
        if any(n in _LENS_CORRECTIONS for n in names)
    }


def _refuse_lens_corrections(recon, reason: str) -> None:
    """Raise ``ValueError`` when an image of ``recon`` carries a non-zero
    radial correction or rolling-shutter rates, naming the first such camera
    and its corrections; ``reason`` says why the caller cannot hold them."""
    corrected = _lens_corrected_cameras(recon)
    if not corrected:
        return
    camera, names = next(iter(corrected.items()))
    what = " and ".join(_LENS_CORRECTIONS[n] for n in names)
    raise ValueError(f"The images of camera {camera} carry {what}. {reason}")


def _colmap_params(model: str, width: int, height: int, parameters: dict) -> list:
    """COLMAP's positional parameter array for a camera of ``model`` and size
    with the named ``parameters``. ``ValueError`` for a model COLMAP lacks."""
    if model == EQUIRECTANGULAR:
        return [float(width), float(height)]
    param_names = _CAMERA_PARAM_NAMES.get(model)
    if param_names is None:
        raise ValueError(f"Unsupported camera model: {model}")
    return [parameters[name] for name in param_names]


def _refuse_panorama(model: str, what: str) -> None:
    """Raise ``ValueError`` when ``model`` is ``EQUIRECTANGULAR``; ``what`` says
    what needs an image a lens took, as the start of the message."""
    if model == EQUIRECTANGULAR:
        raise ValueError(
            f"{what} and an EQUIRECTANGULAR camera is a full 360° × 180° panorama"
        )


def _unread_colmap_model_message(model: str) -> str:
    """What to say of a camera whose model is not in ``CAMERA_MODEL_NAMES``.

    The first form is for a model COLMAP has, and is the Rust COLMAP reader's
    message for it but for the camera and the model ID."""
    names = ", ".join(CAMERA_MODEL_NAMES)
    if model in COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES:
        return (
            f"sfmtool does not read COLMAP's camera model {model}; "
            f"the models it reads are {names}"
        )
    return f"unknown COLMAP camera model {model}; the models sfmtool reads are {names}"


def get_intrinsic_matrix(camera) -> np.ndarray:
    """Extract intrinsic matrix K from a camera object, for a caller that works
    on its pixels as a perspective image's.

    Accepts either a pycolmap.Camera or a CameraIntrinsics object. An
    ``EQUIRECTANGULAR`` camera raises ``ValueError``: no matrix takes a full
    panorama's pixels to rays.

    Args:
        camera: pycolmap.Camera or CameraIntrinsics object

    Returns:
        3x3 intrinsic matrix K
    """
    from .._sfmtool.geometry import CameraIntrinsics

    is_intrinsics = isinstance(camera, CameraIntrinsics)
    model_name = camera.model if is_intrinsics else camera.model.name
    _refuse_panorama(
        model_name, "The epipolar geometry of an image pair needs lens images,"
    )
    if is_intrinsics:
        return np.asarray(camera.intrinsic_matrix())

    params = camera.params

    if model_name in (
        "PINHOLE",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FISHEYE",
        "FULL_OPENCV",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
    ):
        fx, fy = params[0], params[1]
        cx, cy = params[2], params[3]
    elif model_name in (
        "SIMPLE_PINHOLE",
        "SIMPLE_FISHEYE",
        "SIMPLE_RADIAL",
        "SIMPLE_RADIAL_FISHEYE",
    ):
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model_name == "RADIAL":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model_name == "RADIAL_FISHEYE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    else:
        raise ValueError(f"Unsupported camera model: {model_name}")

    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def colmap_camera_from_intrinsics(camera_meta, *, width=None, height=None):
    """Convert CameraIntrinsics to pycolmap.Camera object.

    Each COLMAP model crosses as itself, `EQUIRECTANGULAR` with the image size
    as its `w` and `h`. `SFMTOOL_FISHEYE` and
    `SFMTOOL_PINHOLE`, which no COLMAP model represents, raise ValueError. So
    does an image's intrinsics with a radial correction or rolling-shutter
    rates, which only an `SFMTOOL_PINHOLE` camera carries.

    Args:
        camera_meta: CameraIntrinsics object
        width: Image width in pixels. If None, uses width from camera_meta.
        height: Image height in pixels. If None, uses height from camera_meta.

    Returns:
        pycolmap.Camera object
    """
    import pycolmap

    d = camera_meta.to_dict()
    model = d["model"]
    params = d["parameters"]

    if width is None:
        width = camera_meta.width
    if height is None:
        height = camera_meta.height

    if model in SFMTOOL_SPLINE_MODELS:
        # The radial spline is not expressible in any COLMAP model, and
        # exporting a lossy approximation silently would corrupt downstream
        # geometry.
        raise ValueError(
            f"camera model '{model}' has no COLMAP representation; "
            "convert the reconstruction to a COLMAP camera model or "
            "undistort it first"
        )

    return pycolmap.Camera(
        model=model,
        width=width,
        height=height,
        params=_colmap_params(model, width, height, params),
    )


def pycolmap_camera_to_intrinsics(camera):
    """Convert a pycolmap.Camera to a CameraIntrinsics object.

    A camera of a model outside ``CAMERA_MODEL_NAMES`` raises ``ValueError``
    naming the model, and the camera where it has an ID.
    An ``EQUIRECTANGULAR`` camera whose ``w`` and ``h`` are not its image size,
    which COLMAP allows, raises ``ValueError``: a CameraIntrinsics of that model
    is always the full panorama of its image.
    """
    import pycolmap

    from .._sfmtool.geometry import CameraIntrinsics

    model_name = camera.model.name
    params = camera.params
    if model_name not in CAMERA_MODEL_NAMES:
        has_id = camera.camera_id != pycolmap.INVALID_CAMERA_ID
        prefix = f"camera {camera.camera_id}: " if has_id else ""
        raise ValueError(prefix + _unread_colmap_model_message(model_name))
    if model_name == EQUIRECTANGULAR:
        w, h = (float(v) for v in params)
        if not (
            abs(w - camera.width) <= _PANORAMA_SIZE_TOLERANCE_PX
            and abs(h - camera.height) <= _PANORAMA_SIZE_TOLERANCE_PX
        ):
            raise ValueError(
                f"an EQUIRECTANGULAR camera has w = {w:g}, h = {h:g} on a "
                f"{camera.width}x{camera.height} image; sfmtool reads only a "
                "panorama that covers its whole image, whose w and h are the image "
                "width and height"
            )
        return CameraIntrinsics(model_name, camera.width, camera.height, {})
    names = _CAMERA_PARAM_NAMES[model_name]
    parameters = {name: float(value) for name, value in zip(names, params)}

    return CameraIntrinsics.from_dict(
        {
            "model": model_name,
            "width": camera.width,
            "height": camera.height,
            "parameters": parameters,
        }
    )
