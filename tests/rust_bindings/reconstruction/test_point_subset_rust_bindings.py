# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `SfmrReconstruction.select_point_subset`,
`select_point_subset_of_tracks` and
`SfmrReconstruction.filter_observations_by_mask` on the seoul_bull ground
truth: the caps and the floor, the three orders, the image restriction, the
errors, the function on tracks giving what the method gives, and the subset
value saving and loading. See ``specs/core/reconstruction/point-subset.md``."""

import shutil

import numpy as np
import pytest

from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import (
    SfmrReconstruction,
    select_point_subset_of_tracks,
)
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

GROUND_TRUTH_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"


@pytest.fixture(scope="module")
def recon():
    return SfmrReconstruction.load(GROUND_TRUTH_V02)


def _per_image(recon, keep_observation):
    return np.bincount(
        recon.track_image_indexes[keep_observation], minlength=recon.image_count
    )


def _kept_track_lengths(recon, subset):
    rows = recon.track_point_indexes[subset["keep_observation"]]
    return np.bincount(rows, minlength=recon.point_count)[subset["keep_point"]]


def test_the_caps_and_the_floor_hold(recon):
    subset = recon.select_point_subset(
        100, max_observations_per_image=40, min_observations_per_image=25
    )
    keep_point = subset["keep_point"]
    keep_observation = subset["keep_observation"]
    assert keep_point.dtype == np.bool_ and keep_point.shape == (recon.point_count,)
    assert keep_observation.shape == (recon.observation_count,)
    assert subset["points_eligible"] == int(np.sum(recon.observation_counts >= 2))
    assert int(keep_point.sum()) == subset["points_kept"]
    assert int(keep_observation.sum()) == subset["observations_kept"]
    assert subset["points_kept"] - subset["points_kept_for_coverage"] <= 100
    per_image = _per_image(recon, keep_observation)
    assert per_image.max() <= 40
    assert per_image.min() >= 25
    assert len(subset["images_below_minimum"]) == 0
    # Every kept row belongs to a kept point, and every kept point keeps two.
    assert keep_point[recon.track_point_indexes[keep_observation]].all()
    assert _kept_track_lengths(recon, subset).min() >= 2


def test_with_no_floor_given_a_cap_below_20_is_the_floor(recon):
    """A cap of 10 alone selects as a floor of 10 would, topping images up
    rather than refusing the default floor of 20."""
    alone = recon.select_point_subset(5, max_observations_per_image=10)
    floored = recon.select_point_subset(
        5, max_observations_per_image=10, min_observations_per_image=10
    )
    assert alone["points_kept_for_coverage"] > 0
    assert np.array_equal(alone["keep_observation"], floored["keep_observation"])


def test_a_rank_takes_the_lowest_first(recon):
    errors = recon.rms_reprojection_errors.astype(np.float64)
    subset = recon.select_point_subset(
        100, order="rank", rank=errors, min_observations_per_image=0
    )
    kept = errors[subset["keep_point"]]
    dropped = errors[~subset["keep_point"] & (recon.observation_counts >= 2)]
    assert subset["points_kept"] == 100
    assert kept.max() <= dropped.min()


def test_a_random_subset_keeps_the_error_distribution(recon):
    errors = recon.rms_reprojection_errors
    subset = recon.select_point_subset(
        100, order="random", seed=4, min_observations_per_image=0
    )
    # Each point's place in the sorted errors, from 0 to 1: a subset that
    # does not prefer either end has a mean place near 0.5 (the standard
    # deviation of the mean of 100 of these 275 is about 0.023), and one that
    # took the 100 lowest errors would sit near 0.18.
    place = np.argsort(np.argsort(errors, kind="stable"), kind="stable") / (
        len(errors) - 1
    )
    mean = place[subset["keep_point"]].mean()
    assert abs(mean - 0.5) < 0.08, mean


def test_the_seed_and_the_order_decide_the_subset(recon):
    a = recon.select_point_subset(100, order="spread", seed=1)
    b = recon.select_point_subset(100, order="spread", seed=1)
    c = recon.select_point_subset(100, order="spread", seed=2)
    d = recon.select_point_subset(100, order="random", seed=1)
    np.testing.assert_array_equal(a["keep_point"], b["keep_point"])
    assert not np.array_equal(a["keep_point"], c["keep_point"])
    assert not np.array_equal(a["keep_point"], d["keep_point"])


def test_the_images_restrict_the_selection(recon):
    images = np.zeros(recon.image_count, dtype=bool)
    images[:5] = True
    subset = recon.select_point_subset(60, images=images)
    kept_images = recon.track_image_indexes[subset["keep_observation"]]
    assert kept_images.max() < 5
    # Only the window's own images can fall below the floor.
    assert all(i < 5 for i in subset["images_below_minimum"])


def test_the_filter_builds_a_value_that_saves(recon, tmp_path):
    subset = recon.select_point_subset(
        150, max_observations_per_image=30, min_observations_per_image=20
    )
    smaller = recon.filter_observations_by_mask(
        subset["keep_point"], subset["keep_observation"]
    )
    assert smaller.point_count == subset["points_kept"]
    assert smaller.observation_count == subset["observations_kept"]
    np.testing.assert_array_equal(
        smaller.positions_xyzw, recon.positions_xyzw[subset["keep_point"]]
    )
    np.testing.assert_array_equal(
        smaller.keypoints_xy, recon.keypoints_xy[subset["keep_observation"]]
    )
    # A point that kept every observation keeps its stored error; one that
    # lost some is scored again over the rest.
    full = (
        np.bincount(
            recon.track_point_indexes[subset["keep_observation"]],
            minlength=recon.point_count,
        )
        == recon.observation_counts
    )[subset["keep_point"]]
    assert full.any() and (~full).any()
    np.testing.assert_array_equal(
        smaller.rms_reprojection_errors[full],
        recon.rms_reprojection_errors[subset["keep_point"]][full],
    )
    assert not np.array_equal(
        smaller.rms_reprojection_errors[~full],
        recon.rms_reprojection_errors[subset["keep_point"]][~full],
    )
    # Beside a copy of the workspace marker, which a load resolves.
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    path = tmp_path / "subset.sfmr"
    smaller.save(path)
    loaded = SfmrReconstruction.load(path)
    assert loaded.point_count == smaller.point_count
    assert loaded.observation_count == smaller.observation_count


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"order": "best"}, 'unknown order "best"'),
        ({"order": "rank"}, 'order="rank" needs a rank'),
        ({"rank": np.zeros(3)}, 'read only with order="rank"'),
        ({"order": "rank", "rank": np.zeros(3)}, "the rank has 3 entries"),
        (
            {"max_observations_per_image": 10, "min_observations_per_image": 30},
            "the minimum of 30 observations per image is above the cap of 10",
        ),
        ({"min_track_length": 0}, "minimum track length is zero"),
        ({"images": np.ones(2, dtype=bool)}, "image flags have 2 entries"),
    ],
)
def test_bad_arguments_raise_value_error(recon, kwargs, message):
    with pytest.raises(ValueError, match=message):
        recon.select_point_subset(10, **kwargs)


def test_a_zero_cap_raises_value_error(recon):
    with pytest.raises(ValueError, match="the point cap is zero"):
        recon.select_point_subset(0)


def test_a_kept_point_with_no_observations_raises_value_error(recon):
    keep_observation = np.ones(recon.observation_count, dtype=bool)
    keep_observation[recon.track_point_indexes == 3] = False
    with pytest.raises(
        ValueError,
        match="point 3 is kept with none of its observations, and a "
        "reconstruction holds no point without an observation",
    ):
        recon.filter_observations_by_mask(
            np.ones(recon.point_count, dtype=bool), keep_observation
        )


def test_masks_of_the_wrong_length_raise_value_error(recon):
    keep_observation = np.ones(recon.observation_count, dtype=bool)
    with pytest.raises(ValueError, match="keep_point has 3 entries"):
        recon.filter_observations_by_mask(np.ones(3, dtype=bool), keep_observation)


def test_a_progress_receives_the_phases_of_both_calls(recon):
    events = []
    subset = recon.select_point_subset(
        50, max_observations_per_image=10, progress=Progress(on_event=events.append)
    )
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["Find eligible points", "Order points", "Select points"]
    assert any(isinstance(e, Event.Count) for e in events)
    events.clear()
    recon.filter_observations_by_mask(
        subset["keep_point"],
        subset["keep_observation"],
        progress=Progress(on_event=events.append),
    )
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == [
        "Take out rows",
        "Score points again",
        "Compute depth statistics",
    ]
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    points = [(done, total) for done, total, unit in counts if unit == "points"]
    images = [(done, total) for done, total, unit in counts if unit == "images"]
    assert len(points) + len(images) == len(counts)
    assert points[-1][0] == points[-1][1] > 0
    assert images[-1] == (recon.image_count, recon.image_count)
    fractions = [e.of_whole for e in events if isinstance(e, Event.Fraction)]
    # Never back, but for the rounding of the shares' ends.
    assert np.all(np.diff(fractions) >= -1e-6)
    assert fractions[-1] == pytest.approx(1.0)


def test_a_cancelled_progress_raises_interrupted_error(recon):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        recon.select_point_subset(50, progress=progress)
    keep_point = np.ones(recon.point_count, dtype=bool)
    keep_observation = np.ones(recon.observation_count, dtype=bool)
    with pytest.raises(InterruptedError):
        recon.filter_observations_by_mask(
            keep_point, keep_observation, progress=progress
        )


def _tracks(recon):
    return (
        recon.track_point_indexes,
        recon.track_image_indexes,
        recon.point_count,
        recon.image_count,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_observations_per_image": 40, "min_observations_per_image": 25},
        {"order": "spread", "seed": 3},
        {"order": "random", "seed": 5, "min_track_length": 3},
        {"order": "rank", "min_observations_per_image": 0},
        {"images": np.arange(17) < 9},
    ],
)
def test_the_function_on_tracks_returns_what_the_method_returns(recon, kwargs):
    if kwargs.get("order") == "rank":
        kwargs = {**kwargs, "rank": recon.rms_reprojection_errors.astype(np.float64)}
    expected = recon.select_point_subset(100, **kwargs)
    got = select_point_subset_of_tracks(
        *_tracks(recon), 100, positions_xyzw=recon.positions_xyzw, **kwargs
    )
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key], value, err_msg=key)
    assert 0 < expected["points_kept"] < recon.point_count


def test_without_positions_no_point_is_counted_at_infinity():
    # The kerry_park ground truth holds points at infinity.
    recon = SfmrReconstruction.load(KERRY_PARK_DIR / "kerry_park_ground_truth_v01.sfmr")
    expected = recon.select_point_subset(300, seed=2)
    got = select_point_subset_of_tracks(*_tracks(recon), 300, seed=2)
    assert expected["infinity_points_eligible"] > 0
    assert got["infinity_points_eligible"] == 0
    assert got["infinity_points_kept"] == 0
    np.testing.assert_array_equal(got["keep_point"], expected["keep_point"])
    np.testing.assert_array_equal(got["keep_observation"], expected["keep_observation"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda p, i, n, m, x: (p, i[:-1], n, m, x),
            "image_indexes has",
        ),
        (
            lambda p, i, n, m, x: (p, i, n - 1, m, x[:-1]),
            r"point_indexes\[\d+\] is \d+, and there are",
        ),
        (
            lambda p, i, n, m, x: (p, i, n, 3, x),
            r"image_indexes\[\d+\] is \d+, and there are 3",
        ),
        (
            lambda p, i, n, m, x: (p[::-1].copy(), i[::-1].copy(), n, m, x),
            "not sorted by point index",
        ),
        (
            lambda p, i, n, m, x: (p, i, n, m, x[:-1]),
            "the positions have",
        ),
        (
            lambda p, i, n, m, x: (p, i, n, m, x[:, :3].copy()),
            r"positions_xyzw must have shape \(point_count, 4\)",
        ),
        (
            lambda p, i, n, m, x: (p, i, n, m, None),
            "the spread order needs the points' positions",
        ),
    ],
)
def test_bad_track_arrays_raise_value_error(recon, change, message):
    p, i, n, m, x = change(*_tracks(recon), recon.positions_xyzw)
    with pytest.raises(ValueError, match=message):
        select_point_subset_of_tracks(p, i, n, m, 10, positions_xyzw=x, order="spread")


def test_the_function_on_tracks_takes_the_methods_argument_errors(recon):
    with pytest.raises(ValueError, match='unknown order "best"'):
        select_point_subset_of_tracks(*_tracks(recon), 10, order="best")
    with pytest.raises(ValueError, match="the point cap is zero"):
        select_point_subset_of_tracks(*_tracks(recon), 0)
