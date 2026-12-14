# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The argument checks of `sfmtool.fileio.write_colmap_db` and
`write_colmap_binary`.

An array whose rows have the wrong width is a `ValueError` naming it, raised
by the binding as it reads the array. Arrays of the right width whose lengths
disagree, or a camera, image, point or feature index out of range, are an
`OSError` from the writer, raised before anything is written. Neither writer panics on such
input.
"""

import numpy as np
import pytest

from sfmtool.fileio import write_colmap_binary, write_colmap_db
from sfmtool.geometry import CameraIntrinsics


def _camera():
    return CameraIntrinsics(
        "SIMPLE_PINHOLE",
        640,
        480,
        {"focal_length": 500.0, "principal_point_x": 320.0, "principal_point_y": 240.0},
    )


def _db_data():
    """A valid two-image, one-camera `write_colmap_db` argument."""
    return {
        "cameras": [_camera()],
        "image_names": ["a.jpg", "b.jpg"],
        "camera_indexes": np.zeros(2, dtype=np.uint32),
        "quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        "translations_xyz": np.zeros((2, 3)),
        "keypoints_per_image": [np.zeros((1, 2)), np.zeros((1, 2))],
        "descriptors_per_image": [np.zeros((1, 128), np.uint8)] * 2,
        "pose_priors": [
            {
                "position": np.zeros(3),
                "position_covariance": np.eye(3),
                "coordinate_system": 2,
            }
        ]
        * 2,
        "two_view_geometries": [
            {
                "image_idx1": 0,
                "image_idx2": 1,
                "matches": np.zeros((1, 2), np.uint32),
                "config": 2,
                "f_matrix": np.eye(3),
                "qvec_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
                "tvec": np.array([1.0, 0.0, 0.0]),
            }
        ],
    }


def _binary_data():
    """A valid two-image, one-point `write_colmap_binary` argument, the two
    images taken together by a rig of two sensors that share the camera."""
    return {
        "cameras": [_camera()],
        "image_names": ["a.jpg", "b.jpg"],
        "camera_indexes": np.zeros(2, dtype=np.uint32),
        "quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        "translations_xyz": np.zeros((2, 3)),
        "positions_xyz": np.array([[0.0, 0.0, -1.0]]),
        "colors_rgb": np.zeros((1, 3), np.uint8),
        "reprojection_errors": np.zeros(1, np.float32),
        "track_image_indexes": np.array([0, 1], np.uint32),
        "track_feature_indexes": np.zeros(2, np.uint32),
        "track_point3d_indexes": np.zeros(2, np.uint32),
        "keypoints_per_image": [np.zeros((1, 2)), np.zeros((1, 2))],
        "rig_frame_data": {
            "rigs_metadata": {"rigs": [{"sensor_count": 2, "sensor_offset": 0}]},
            "sensor_camera_indexes": np.zeros(2, np.uint32),
            "sensor_quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            "sensor_translations_xyz": np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            "rig_indexes": np.zeros(1, np.uint32),
            "image_sensor_indexes": np.array([0, 1], np.uint32),
            "image_frame_indexes": np.zeros(2, np.uint32),
        },
    }


def _set_rig(key, value):
    def change(d):
        d["rig_frame_data"] = dict(d["rig_frame_data"], **{key: value})

    return change


def _set_prior(key, value):
    def change(d):
        d["pose_priors"] = [dict(d["pose_priors"][0], **{key: value})] * 2

    return change


def _set_tvg(key, value):
    def change(d):
        d["two_view_geometries"] = [dict(d["two_view_geometries"][0], **{key: value})]

    return change


def _set(key, value):
    def change(d):
        d[key] = value

    return change


_DB_CASES = [
    (
        _set("quaternions_wxyz", np.zeros((2, 3))),
        ValueError,
        r"quaternions_wxyz must have shape \(n, 4\), got \(n, 3\)",
    ),
    (
        _set("quaternions_wxyz", np.tile([1.0, 0.0, 0.0, 0.0], (1, 1))),
        OSError,
        "quaternions_wxyz length 1 != image_names length 2",
    ),
    (
        _set("translations_xyz", np.zeros((1, 3))),
        OSError,
        "translations_xyz length 1 != image_names length 2",
    ),
    (
        _set("camera_indexes", np.zeros(1, np.uint32)),
        OSError,
        "camera_indexes length 1 != image_names length 2",
    ),
    (
        _set("camera_indexes", np.array([0, 5], np.uint32)),
        OSError,
        r"camera_indexes\[1\] is 5, out of range for 1 cameras",
    ),
    (
        _set("keypoints_per_image", [np.zeros((1, 2)), np.zeros((1, 1))]),
        ValueError,
        r"keypoints_per_image\[1\] must have shape \(n, 2\), got \(n, 1\)",
    ),
    (
        _set_prior("position", np.zeros(2)),
        ValueError,
        r"pose_priors\[0\]\.position must have shape \(3,\), got \(2,\)",
    ),
    (
        _set_prior("position_covariance", np.eye(2)),
        ValueError,
        r"pose_priors\[0\]\.position_covariance must have shape \(3, 3\), "
        r"got \(2, 2\)",
    ),
    (
        _set("pose_priors", _db_data()["pose_priors"][:1]),
        OSError,
        "pose_priors length 1 != image_names length 2",
    ),
    (
        _set_tvg("qvec_wxyz", np.zeros(3)),
        ValueError,
        r"two_view_geometries\[0\]\.qvec_wxyz must have shape \(4,\), got \(3,\)",
    ),
    (
        _set_tvg("tvec", np.zeros(2)),
        ValueError,
        r"two_view_geometries\[0\]\.tvec must have shape \(3,\), got \(2,\)",
    ),
    (
        _set_tvg("matches", np.zeros((1, 3), np.uint32)),
        ValueError,
        r"two_view_geometries\[0\]\.matches must have shape \(n, 2\), got \(n, 3\)",
    ),
    (
        _set_tvg("f_matrix", np.eye(2)),
        ValueError,
        r"f_matrix must have shape \(3, 3\), got \(2, 2\)",
    ),
    (
        _set_tvg("image_idx2", 2),
        OSError,
        r"two_view_geometries\[0\]\.image_idx2 is 2, out of range for 2 images",
    ),
]

_BINARY_CASES = [
    (
        _set("quaternions_wxyz", np.zeros((1, 4))),
        OSError,
        "quaternions_wxyz length 1 != image_names length 2",
    ),
    (
        _set("translations_xyz", np.zeros((2, 4))),
        ValueError,
        r"translations_xyz must have shape \(n, 3\), got \(n, 4\)",
    ),
    (
        _set("translations_xyz", np.zeros((1, 3))),
        OSError,
        "translations_xyz length 1 != image_names length 2",
    ),
    (
        _set("positions_xyz", np.zeros((1, 2))),
        ValueError,
        r"positions_xyz must have shape \(n, 3\), got \(n, 2\)",
    ),
    (
        _set("colors_rgb", np.zeros((0, 3), np.uint8)),
        OSError,
        "colors_rgb length 0 != positions_xyz length 1",
    ),
    (
        _set("reprojection_errors", np.zeros(0, np.float32)),
        OSError,
        "reprojection_errors length 0 != positions_xyz length 1",
    ),
    (
        _set("keypoints_per_image", [np.zeros((1, 1)), np.zeros((1, 2))]),
        ValueError,
        r"keypoints_per_image\[0\] must have shape \(n, 2\), got \(n, 1\)",
    ),
    (
        _set("camera_indexes", np.array([0, 5], np.uint32)),
        OSError,
        r"camera_indexes\[1\] is 5, out of range for 1 cameras",
    ),
    (
        _set("track_image_indexes", np.array([0, 2], np.uint32)),
        OSError,
        r"track_image_indexes\[1\] is 2, out of range for 2 images",
    ),
    (
        _set("track_point3d_indexes", np.array([0, 1], np.uint32)),
        OSError,
        r"track_point3d_indexes\[1\] is 1, out of range for 1 points",
    ),
    (
        _set("track_feature_indexes", np.array([0, 1], np.uint32)),
        OSError,
        r"track_feature_indexes\[1\] is 1, out of range for 1 keypoints in image 1",
    ),
    (
        _set_rig("sensor_quaternions_wxyz", np.tile([1.0, 0.0, 0.0, 0.0], (1, 1))),
        ValueError,
        "sensor_quaternions_wxyz length 1 != sensor_camera_indexes length 2",
    ),
    (
        _set_rig("sensor_translations_xyz", np.zeros((2, 2))),
        ValueError,
        r"sensor_translations_xyz must have shape \(n, 3\), got \(n, 2\)",
    ),
    (
        _set_rig("image_frame_indexes", np.zeros(1, np.uint32)),
        ValueError,
        "image_frame_indexes length 1 != image_names length 2",
    ),
    (
        _set_rig("image_sensor_indexes", np.zeros(3, np.uint32)),
        ValueError,
        "image_sensor_indexes length 3 != image_names length 2",
    ),
]


def test_the_unchanged_data_is_written(tmp_path):
    assert write_colmap_db(tmp_path / "a.db", _db_data()) == [1, 2]
    write_colmap_binary(tmp_path / "bin", _binary_data())
    assert (tmp_path / "bin" / "points3D.bin").exists()
    assert (tmp_path / "bin" / "rigs.bin").exists()


@pytest.mark.parametrize(("change", "error", "match"), _DB_CASES)
def test_write_colmap_db_refuses_a_bad_array(tmp_path, change, error, match):
    data = _db_data()
    change(data)
    db_path = tmp_path / "out.db"
    with pytest.raises(error, match=match):
        write_colmap_db(db_path, data)
    assert not db_path.exists()


@pytest.mark.parametrize(("change", "error", "match"), _BINARY_CASES)
def test_write_colmap_binary_refuses_a_bad_array(tmp_path, change, error, match):
    data = _binary_data()
    change(data)
    out_dir = tmp_path / "bin"
    with pytest.raises(error, match=match):
        write_colmap_binary(out_dir, data)
    assert not out_dir.exists()
