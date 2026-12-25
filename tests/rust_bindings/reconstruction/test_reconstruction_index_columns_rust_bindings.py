# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""A reconstruction built from Python whose cameras, counts or track rows name
nothing is refused with ``ValueError``, naming the column and the row."""

import re

import numpy as np
import pytest

from sfmtool.fileio import read_sfmr
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def recon() -> SfmrReconstruction:
    return SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)


def _from_data(**changes) -> SfmrReconstruction:
    data = {**read_sfmr(SEOUL_BULL_GROUND_TRUTH), **changes}
    return SfmrReconstruction.from_data(SEOUL_BULL_GROUND_TRUTH.parent, data)


def _with(column, row, value) -> np.ndarray:
    column = np.array(column)
    column[row] = value
    return column


def _tracks(recon, rows=slice(None), **changes) -> dict:
    """The keyword arguments that replace the tracks with their own ``rows``."""
    kwargs = dict(
        track_image_indexes=np.ascontiguousarray(recon.track_image_indexes[rows]),
        track_point_indexes=np.ascontiguousarray(recon.track_point_indexes[rows]),
        track_feature_indexes=np.zeros(recon.observation_count, dtype=np.uint32),
        keypoints_xy=np.ascontiguousarray(recon.keypoints_xy[rows]),
    )
    return {**kwargs, **changes}


def test_from_data_refuses_a_camera_or_a_count_that_names_nothing(recon):
    last = recon.point_count - 1
    count = int(recon.observation_counts[last])
    with pytest.raises(
        ValueError,
        match="camera_indexes row 0: camera index 9 out of range for 1 cameras",
    ):
        _from_data(camera_indexes=_with(recon.camera_indexes, 0, 9))
    with pytest.raises(
        ValueError,
        match=f"observation_counts row {last} is {count + 5}, but {count} track rows",
    ):
        _from_data(
            observation_counts=_with(recon.observation_counts, last, count + 5)
        )
    with pytest.raises(ValueError, match="colors_rgb has shape"):
        _from_data(colors_rgb=np.array(recon.colors[:-1]))


def test_from_data_sorts_track_rows_out_of_point_order(recon):
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    order = np.random.default_rng(0).permutation(recon.observation_count)
    columns = ("point_indexes", "image_indexes", "keypoints_xy")
    built = _from_data(
        **{name: np.ascontiguousarray(data[name][order]) for name in columns},
        reference_observations=np.full(recon.point_count, -1, dtype=np.int32),
    )
    for name in ("track_point_indexes", "track_image_indexes", "keypoints_xy"):
        np.testing.assert_array_equal(getattr(built, name), getattr(recon, name))
    in_order = _from_data()
    np.testing.assert_array_equal(
        built.rms_reprojection_errors, in_order.rms_reprojection_errors
    )


def test_clone_refuses_counts_that_are_not_each_points_rows(recon):
    counts = np.array(recon.observation_counts)
    last, count = recon.point_count - 1, int(counts[-1])
    same = recon.clone_with_changes(observation_counts=counts)
    np.testing.assert_array_equal(same.observation_counts, counts)
    with pytest.raises(
        ValueError,
        match=f"observation_counts row {last} is {count + 5}, but {count} track rows",
    ):
        recon.clone_with_changes(observation_counts=_with(counts, last, count + 5))
    moved = _with(counts, 0, counts[0] + 1)
    moved[1] -= 1
    with pytest.raises(ValueError, match="observation_counts row 0 is"):
        recon.clone_with_changes(observation_counts=moved)


def test_clone_refuses_track_rows_out_of_point_order(recon):
    assert recon.clone_with_changes(**_tracks(recon)).point_count == recon.point_count
    rows = np.arange(recon.observation_count)[::-1]
    with pytest.raises(ValueError, match="track rows must be in point order"):
        recon.clone_with_changes(**_tracks(recon, rows))


def test_clone_to_another_point_count(recon):
    positions = np.array(recon.positions_xyzw)
    n = recon.point_count

    longer = recon.clone_with_changes(
        positions=np.vstack([positions, positions[:2]]), patches=None
    )
    np.testing.assert_array_equal(
        longer.observation_counts, [*recon.observation_counts, 0, 0]
    )
    # These read every point's observations.
    longer.recompute_point_errors()
    assert longer.rms_reprojection_errors[n:].tolist() == [0.0, 0.0]
    assert longer.inspect_point(0) is not None

    row = int(np.flatnonzero(recon.track_point_indexes == n - 1)[0])
    message = f"track row {row}: point index {n - 1} out of range for {n - 1} points"
    with pytest.raises(ValueError, match=re.escape(message)):
        recon.clone_with_changes(positions=positions[:-1].copy(), patches=None)

    confident = recon.clone_with_changes(
        normal_confidence=np.zeros(n, dtype=np.uint8), patches=None
    )
    with pytest.raises(ValueError, match="normal_confidence length"):
        confident.clone_with_changes(positions=np.vstack([positions, positions[:2]]))


def test_clone_refuses_thumbnails_of_another_image_count(recon):
    with pytest.raises(ValueError, match="thumbnails_y_x_rgb has shape"):
        recon.clone_with_changes(
            thumbnails_y_x_rgb=np.zeros((3, 128, 128, 3), dtype=np.uint8)
        )


def test_subset_refuses_a_rig_frame_that_is_not_there():
    path = SEOUL_BULL_GROUND_TRUTH.parents[1] / "kerry_park"
    recon = SfmrReconstruction.load(path / "kerry_park_ground_truth_v01.sfmr")
    rig = dict(recon.rig_frame_data)
    rig["image_frame_indexes"] = _with(rig["image_frame_indexes"], 0, 999)
    broken = recon.clone_with_changes(rig_frame_data=rig)
    with pytest.raises(
        ValueError, match="image_frame_indexes row 0: frame index 999 out of range"
    ):
        broken.subset_by_image_indices(np.arange(2, dtype=np.uint32))
