# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the image-table edits `SfmrReconstruction.add_images` and
`SfmrReconstruction.sort_images_by_name`, on the seoul_bull v02 ground truth
read in place (the photographs are only read, and nothing is saved) and on the
kerry_park rig, which both refuse."""

import numpy as np
import pytest

from sfmtool.progress import Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import KERRY_PARK_GROUND_TRUTH, SEOUL_BULL_DIR

GROUND_TRUTH_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
TAKEN_OUT = 4


@pytest.fixture(scope="module")
def recon():
    return SfmrReconstruction.load(GROUND_TRUTH_V02)


@pytest.fixture(scope="module")
def kerry_park():
    return SfmrReconstruction.load(KERRY_PARK_GROUND_TRUTH)


@pytest.fixture(scope="module")
def without_one(recon):
    """The ground truth with image `TAKEN_OUT` taken out in memory."""
    keep = np.array(
        [i for i in range(recon.image_count) if i != TAKEN_OUT], dtype=np.uint32
    )
    return recon.subset_by_image_indices(keep)


def test_add_images_appends_an_unposed_image(recon, without_one):
    name = recon.image_names[TAKEN_OUT]
    assert name not in without_one.image_names

    added = without_one.add_images([name])

    assert added.image_count == recon.image_count
    assert added.image_names == without_one.image_names + [name]
    assert np.isnan(added.quaternions_wxyz[-1]).all()
    assert np.isnan(added.translations[-1]).all()
    assert added.camera_indexes[-1] == 0
    assert added.image_file_hashes[-1] == recon.image_file_hashes[TAKEN_OUT]
    # The existing images and every point are as they were.
    np.testing.assert_array_equal(
        added.quaternions_wxyz[:-1], without_one.quaternions_wxyz
    )
    np.testing.assert_array_equal(added.positions_xyzw, without_one.positions_xyzw)
    np.testing.assert_array_equal(
        added.track_image_indexes, without_one.track_image_indexes
    )
    # This object is not changed.
    assert without_one.image_count == recon.image_count - 1


def test_add_images_takes_a_named_camera_and_a_progress(recon, without_one):
    name = recon.image_names[TAKEN_OUT]
    added = without_one.add_images([name], [0], progress=Progress())
    assert added.image_names[-1] == name
    assert added.camera_indexes[-1] == 0


def test_add_images_of_nothing_returns_the_value_unchanged(recon):
    assert recon.add_images([]).content_xxh128 == recon.content_xxh128


def test_add_images_refusals_raise(recon, without_one, kerry_park):
    name = recon.image_names[TAKEN_OUT]
    with pytest.raises(ValueError, match="already an image"):
        recon.add_images([name])
    with pytest.raises(ValueError, match="more than once"):
        without_one.add_images([name, name])
    with pytest.raises(ValueError, match="camera 3 does not exist"):
        without_one.add_images([name], [3])
    with pytest.raises(ValueError, match="cameras has 2 entries and image_names has 1"):
        without_one.add_images([name], [None, None])
    with pytest.raises(ValueError, match="rig frames"):
        kerry_park.add_images(["no_such_image.jpg"])
    with pytest.raises(ValueError, match="not a path relative"):
        without_one.add_images(["../" + name])
    with pytest.raises(OSError, match="no_such_image.jpg"):
        without_one.add_images(["no_such_image.jpg"])
    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        without_one.add_images([name], progress=cancelled)


def test_sort_images_by_name_puts_the_images_back_in_order(recon):
    order = np.arange(recon.image_count, dtype=np.uint32)[::-1].copy()
    reversed_ = recon.subset_by_image_indices(order)
    assert reversed_.image_names == recon.image_names[::-1]

    sorted_, new_indexes = reversed_.sort_images_by_name()

    assert new_indexes.dtype == np.uint32
    np.testing.assert_array_equal(new_indexes, order)
    assert sorted_.image_names == recon.image_names
    np.testing.assert_array_equal(sorted_.quaternions_wxyz, recon.quaternions_wxyz)
    np.testing.assert_array_equal(sorted_.translations, recon.translations)
    np.testing.assert_array_equal(sorted_.positions_xyzw, recon.positions_xyzw)
    np.testing.assert_array_equal(
        sorted_.track_image_indexes, recon.track_image_indexes
    )
    assert sorted_.content_xxh128 == ""
    # This object is not changed.
    assert reversed_.image_names == recon.image_names[::-1]


def test_sort_images_by_name_of_sorted_images_is_the_identity(recon):
    sorted_, new_indexes = recon.sort_images_by_name()
    np.testing.assert_array_equal(new_indexes, np.arange(recon.image_count))
    assert sorted_.content_xxh128 == recon.content_xxh128


def test_sort_images_by_name_refuses_a_rig(kerry_park):
    with pytest.raises(ValueError, match="rig frames"):
        kerry_park.sort_images_by_name()
