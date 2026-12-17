# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`build_covisibility_pairs` and `build_frustum_intersection_pairs` take a
reconstruction and return its image pairs."""

from collections import Counter
from itertools import combinations

import pytest

from sfmtool.analysis import (
    build_covisibility_pairs,
    build_frustum_intersection_pairs,
)
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def recon():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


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
