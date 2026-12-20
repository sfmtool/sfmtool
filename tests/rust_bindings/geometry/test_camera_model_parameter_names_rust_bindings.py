# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The camera model registry's parameter names as the bindings give them:
`camera_model_parameter_names()`, `CameraIntrinsics.parameter_names` and
`COLMAP_CAMERA_MODEL_NAMES` (specs/core/camera/camera-model-registry.md
§ "Python")."""

from sfmtool.camera.cameras import CAMERA_MODEL_NAMES
from sfmtool.fileio import COLMAP_CAMERA_MODEL_NAMES
from sfmtool.geometry import CameraIntrinsics, camera_model_parameter_names

# The registry's `camera_models!` table in `registry.rs`, models and names in
# the order it declares them.
_REGISTRY = {
    "PINHOLE": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
    ),
    "SIMPLE_PINHOLE": ("focal_length", "principal_point_x", "principal_point_y"),
    "SIMPLE_RADIAL": (
        "focal_length",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
    ),
    "RADIAL": (
        "focal_length",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
    ),
    "OPENCV": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
        "tangential_distortion_p1",
        "tangential_distortion_p2",
    ),
    "OPENCV_FISHEYE": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
        "radial_distortion_k3",
        "radial_distortion_k4",
    ),
    "SIMPLE_RADIAL_FISHEYE": (
        "focal_length",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
    ),
    "RADIAL_FISHEYE": (
        "focal_length",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
    ),
    "THIN_PRISM_FISHEYE": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
        "tangential_distortion_p1",
        "tangential_distortion_p2",
        "radial_distortion_k3",
        "radial_distortion_k4",
        "thin_prism_sx1",
        "thin_prism_sy1",
    ),
    "RAD_TAN_THIN_PRISM_FISHEYE": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k0",
        "radial_distortion_k1",
        "radial_distortion_k2",
        "radial_distortion_k3",
        "radial_distortion_k4",
        "radial_distortion_k5",
        "tangential_distortion_p0",
        "tangential_distortion_p1",
        "thin_prism_s0",
        "thin_prism_s1",
        "thin_prism_s2",
        "thin_prism_s3",
    ),
    "FULL_OPENCV": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
        "radial_distortion_k1",
        "radial_distortion_k2",
        "tangential_distortion_p1",
        "tangential_distortion_p2",
        "radial_distortion_k3",
        "radial_distortion_k4",
        "radial_distortion_k5",
        "radial_distortion_k6",
    ),
    "EQUIRECTANGULAR": (
        "focal_length_x",
        "focal_length_y",
        "principal_point_x",
        "principal_point_y",
    ),
    "EQUIDISTANT_FISHEYE": ("focal_length", "principal_point_x", "principal_point_y"),
}


def test_parameter_names_are_the_registry_s_in_its_order():
    """Models and names in declaration order, not the sorted order of a
    camera's `parameters` (FULL_OPENCV's tangential terms come before `k3`)."""
    names = camera_model_parameter_names()
    assert list(names.items()) == list(_REGISTRY.items())
    assert names["FULL_OPENCV"] != tuple(sorted(names["FULL_OPENCV"]))


def test_each_call_returns_a_new_dict():
    names = camera_model_parameter_names()
    names.clear()
    assert camera_model_parameter_names()


def test_a_camera_s_parameter_names_are_its_model_s():
    """`CameraIntrinsics.parameter_names` is the table's row for the camera's
    model, and names each key of `parameters` once."""
    for model, names in camera_model_parameter_names().items():
        camera = CameraIntrinsics(
            model, 640, 480, {name: 1.0 + i for i, name in enumerate(names)}
        )
        assert camera.parameter_names == list(names), model
        assert sorted(camera.parameter_names) == sorted(camera.parameters), model


def test_a_spline_camera_names_its_coefficients_by_index():
    """The spline models are not in the table; a camera of one names its
    coefficients in index order, so `bspline_c10` follows `bspline_c9`."""
    count = 11
    parameters = {
        "focal_length": 300.0,
        "principal_point_x": 320.0,
        "principal_point_y": 240.0,
        "bspline_theta_max": 1.5,
        "bspline_coeff_count": float(count),
        **{f"bspline_c{i}": 0.0 for i in range(count)},
    }
    camera = CameraIntrinsics("SFMTOOL_FISHEYE", 640, 480, parameters)
    assert "SFMTOOL_FISHEYE" not in camera_model_parameter_names()
    assert camera.parameter_names[-count:] == [f"bspline_c{i}" for i in range(count)]
    assert sorted(camera.parameter_names) == sorted(camera.parameters)


def test_colmap_models_in_colmap_id_order():
    """COLMAP's models, by COLMAP model ID, each a model of the registry; the
    `--camera-model` vocabulary is exactly these."""
    assert COLMAP_CAMERA_MODEL_NAMES == (
        "SIMPLE_PINHOLE",
        "PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FULL_OPENCV",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
    )
    assert set(COLMAP_CAMERA_MODEL_NAMES) <= set(camera_model_parameter_names())
    assert CAMERA_MODEL_NAMES == COLMAP_CAMERA_MODEL_NAMES
