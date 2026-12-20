# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`compute_camera_directions`, `build_covisibility_pairs` and
`build_frustum_intersection_pairs` take a reconstruction and return its
images' viewing directions and its image pairs."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from sfmtool.analysis import (
    build_covisibility_pairs,
    build_frustum_intersection_pairs,
    compute_camera_directions,
)
from sfmtool.geometry import RotQuaternion
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def recon():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


def _cam_from_world_looking_along(forward, up_hint=(0.0, 0.0, 1.0)):
    """The wxyz quaternion of a camera looking along ``forward``: the rows of
    its world-to-camera rotation are ``[right, up, -forward]``, since a camera
    looks down its own -Z axis."""
    forward = np.asarray(forward, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up_hint, dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    r_cam_from_world = np.vstack([right, up, -forward])
    return RotQuaternion.from_rotation_matrix(r_cam_from_world).to_wxyz_array()


def test_camera_directions_point_where_each_camera_looks(recon):
    """An identity rotation looks along world -Z, and a camera turned to look
    along a direction gets that direction back, not its negation."""
    forwards = np.array(
        [[1.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 4.0, -1.0], [0.0, -1.0, 0.5]]
    )
    quaternions = recon.quaternions_wxyz.copy()
    quaternions[0] = [1.0, 0.0, 0.0, 0.0]
    for i, forward in enumerate(forwards, start=1):
        quaternions[i] = _cam_from_world_looking_along(forward)
    posed = recon.clone_with_changes(quaternions_wxyz=quaternions)

    directions = compute_camera_directions(posed)
    assert directions.shape == (recon.image_count, 3)
    assert directions.dtype == np.float64
    np.testing.assert_allclose(directions[0], [0.0, 0.0, -1.0], atol=1e-12)
    expected = forwards / np.linalg.norm(forwards, axis=1, keepdims=True)
    np.testing.assert_allclose(directions[1:5], expected, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, atol=1e-12)


def test_covisibility_pairs_count_the_points_each_pair_shares(recon):
    """With the angle filter off, each pair's count is the number of points
    both images observe, counted from the track columns."""
    images_of_point = {}
    for point, image in zip(
        recon.track_point_indexes.tolist(), recon.track_image_indexes.tolist()
    ):
        images_of_point.setdefault(point, set()).add(image)
    expected = Counter()
    for images in images_of_point.values():
        expected.update(combinations(sorted(images), 2))

    pairs = build_covisibility_pairs(recon, angle_threshold_deg=180.0)
    assert {(i, j): c for i, j, c in pairs} == dict(expected)
    assert all(type(v) is int for pair in pairs for v in pair)
    assert [c for _, _, c in pairs] == sorted((c for _, _, c in pairs), reverse=True)
    # The default 90 degree filter keeps a subset.
    filtered = build_covisibility_pairs(recon)
    assert set(filtered) <= set(pairs)


def test_frustum_intersection_pairs_of_a_reconstruction(recon):
    """Every pair is ``i < j`` with a positive volume, sorted by volume
    descending, and the same seed gives the same pairs."""
    pairs = build_frustum_intersection_pairs(recon, num_samples=20)
    assert pairs
    assert all(i < j < recon.image_count and v > 0.0 for i, j, v in pairs)
    assert all(type(v) is float for _, _, v in pairs)
    assert [v for _, _, v in pairs] == sorted((v for _, _, v in pairs), reverse=True)
    assert build_frustum_intersection_pairs(recon, num_samples=20) == pairs
    assert build_frustum_intersection_pairs(recon, num_samples=20, seed=7) != pairs
