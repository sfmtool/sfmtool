# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the op Expand All Track Views run by ``sfmtool.ops.run`` on a
reconstruction, which adds to each point's track an
observation in every image that sees the point's patch and that the track's
thresholds take in.

They run on six points of the seoul_bull ground truth and its photographs,
with one observation taken out of three of the tracks. The ground truth is
read in place and never written.
"""

import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb
from sfmtool.ops import op_help, op_info, parse_op_text, run
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    with_shortened_tracks,
)

OP = "expand_all_track_views"

POINTS = 6

SKIP_REASONS = [
    "no_observations",
    "no_patch_frame",
    "search_refused",
    "evaluation_refused",
    "observation_turned_out",
    "no_bitmap",
    "commit_refused",
]


def expand_track_views(recon, images=None, *, params=None, progress=None):
    """The op run on ``recon``: the resulting reconstruction and the values."""
    done = run(
        OP, EditedReconstruction(recon), params, images=images, progress=progress
    )
    assert done.changed == (done.values["added"] > 0)
    return done.reconstruction.materialize()[0], done.values


def _shortened():
    return with_shortened_tracks(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), POINTS
    )


@pytest.fixture(scope="module")
def shortened():
    """Six points, and the image taken out of each of the first three
    tracks."""
    return _shortened()


@pytest.fixture(scope="module")
def images(shortened):
    """The ground truth's photographs, one per image."""
    recon, _ = shortened
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]


@pytest.fixture(scope="module")
def expanded(shortened, images):
    recon, _ = shortened
    return expand_track_views(recon, images)


def _observations(recon, point):
    """Each observation of ``point``: its image and its keypoint."""
    rows = np.flatnonzero(np.asarray(recon.track_point_indexes) == point)
    images = np.asarray(recon.track_image_indexes)[rows]
    keypoints = np.asarray(recon.keypoints_xy)[rows]
    return [(int(i), tuple(k.tolist())) for i, k in zip(images, keypoints)]


def test_a_run_adds_observations_and_reports_them(shortened, expanded):
    recon, removed = shortened
    out, report = expanded
    assert isinstance(out, SfmrReconstruction)
    assert out.point_count == recon.point_count == POINTS
    assert report["added"] >= 1
    assert out.observation_count == recon.observation_count + report["added"]

    regained = 0
    for point, status in enumerate(report["points"]):
        assert status["index"] == point
        outcome = status["outcome"]
        assert outcome["kind"] == "searched"
        before = _observations(recon, point)
        after = _observations(out, point)
        # No observation the point had is gone or moved.
        assert [o for o in after if o in before] == before
        gained = [image for image, _ in after if image not in dict(before)]
        assert gained == outcome["added_images"]
        assert outcome["added"] == len(gained) <= outcome["candidates"]
        assert len(after) == len(before) + len(gained)
        if point < len(removed):
            regained += removed[point] in gained
    # A shortened track gains back the image taken out of it where the
    # geometry admits it and the thresholds take it in; not every real track
    # does.
    assert regained >= 1


def test_the_reports_totals_are_the_sums_of_its_statuses(expanded):
    _, report = expanded
    assert set(report) == {
        "points",
        "searched",
        "expanded",
        "candidates",
        "added",
        "skipped",
    }
    outcomes = [p["outcome"] for p in report["points"]]
    searched = [o for o in outcomes if o["kind"] == "searched"]
    assert report["searched"] == len(searched)
    assert report["expanded"] == sum(o["added"] > 0 for o in searched)
    assert report["candidates"] == sum(o["candidates"] for o in searched)
    assert report["added"] == sum(o["added"] for o in searched)
    assert list(report["skipped"]) == SKIP_REASONS
    assert report["searched"] + sum(report["skipped"].values()) == POINTS


def test_a_run_moves_no_point_and_leaves_its_input_as_it_was(shortened, expanded):
    recon, _ = shortened
    out, _ = expanded
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(recon.positions_xyzw)
    )
    # A grown point's normal is written again from its patch frame, which
    # agrees with the stored one to rounding.
    np.testing.assert_allclose(
        np.asarray(out.normals), np.asarray(recon.normals), rtol=0, atol=1e-6
    )
    fresh, _ = _shortened()
    for column in ("track_image_indexes", "track_point_indexes", "keypoints_xy"):
        np.testing.assert_array_equal(
            np.asarray(getattr(recon, column)), np.asarray(getattr(fresh, column))
        )


def test_the_geometrys_bar_reaches_the_search(shortened, images, expanded):
    """``geometry.min_relative_zncc`` is the bar an image has to reach to be a
    candidate: none reaches the whole of a track's self-agreement here, and
    at a bar of zero every image that sees a patch is one."""
    recon, _ = shortened
    _, default = expanded
    out, at_one = expand_track_views(
        recon, images, params={"geometry": {"min_relative_zncc": 1.0}}
    )
    _, at_zero = expand_track_views(
        recon, images, params={"geometry": {"min_relative_zncc": 0}}
    )
    assert at_one["candidates"] < default["candidates"] < at_zero["candidates"]
    assert at_one["added"] == 0
    # With nothing added, the tracks are the input's.
    for column in ("track_image_indexes", "track_point_indexes", "keypoints_xy"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out, column)), np.asarray(getattr(recon, column))
        )


def test_a_run_that_adds_nothing_leaves_its_input_and_its_indexes(shortened, images):
    """On an input with pending edits, a deleted and a replaced point: every
    live index, and every entry of ``values["points"]``, names the point it
    named before the run."""
    edited = EditedReconstruction(shortened[0])
    edited.delete_point(0)
    replacement = edited.replace_point(3, edited.point(3))
    live = edited.live_indexes().tolist()
    assert live == [1, 2, 4, 5, replacement]
    params = {"geometry": {"min_relative_zncc": 1.0}}
    done = run(OP, edited, params, images=images)
    assert done.changed is False
    assert done.reconstruction.live_indexes().tolist() == live
    assert [done.map.forward(i) for i in live] == live
    assert [p["index"] for p in done.values["points"]] == live


@pytest.mark.parametrize(
    "params",
    [None, {}, {"geometry": {}}, {"geometry": {"enabled": True}}],
    ids=["none", "empty", "empty_group", "switch_alone"],
)
def test_settings_left_out_are_the_defaults(shortened, images, expanded, params):
    recon, _ = shortened
    _, report = expand_track_views(recon, images, params=params)
    assert report == expanded[1]


@pytest.mark.parametrize(
    "params, error, says",
    [
        (
            {"geometry": {"enabled": False}},
            ValueError,
            "`params.geometry.enabled`: no source of views is switched on",
        ),
        (
            {"geometry": {"min_relative_zncc": 1.5}},
            ValueError,
            "`params.geometry.min_relative_zncc`: 1.5 is outside the range",
        ),
        (
            {"geometry": {"min_relative_zncc": float("nan")}},
            ValueError,
            "`params.geometry.min_relative_zncc`: ",
        ),
        (
            {"geometry": {"enabled": "yes"}},
            ValueError,
            "`params.geometry.enabled`: expected",
        ),
        (
            {"geometry": {"radius": 2}},
            ValueError,
            "`params.geometry.radius`: unknown key; the keys here are "
            "`enabled`, `min_relative_zncc`",
        ),
        (
            {"sift": {"enabled": True}},
            ValueError,
            "`params.sift`: unknown key; the keys here are `geometry`",
        ),
        (3, ValueError, "`params`: expected"),
        ({"geometry": {"enabled": object()}}, TypeError, "`params.geometry.enabled`"),
    ],
)
def test_a_setting_it_does_not_take_is_refused_by_path(
    shortened, images, params, error, says
):
    recon, _ = shortened
    with pytest.raises(error) as raised:
        expand_track_views(recon, images, params=params)
    assert says in str(raised.value)


def test_a_run_it_cannot_do_is_refused(shortened, images):
    recon, _ = shortened
    with pytest.raises(ValueError, match="17 views, got 3"):
        expand_track_views(recon, images[:3])
    # The settings are refused before the photographs are read.
    with pytest.raises(ValueError, match="geometry.enabled"):
        expand_track_views(recon, [], params={"geometry": {"enabled": False}})


def test_the_progress_receives_the_stages_and_the_points(shortened, images):
    recon, _ = shortened
    events = []
    progress = Progress(on_event=events.append)
    expand_track_views(recon, images, progress=progress)
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["expand track views", "write back"]
    counts = [e for e in events if isinstance(e, Event.Count)]
    assert {(c.total, c.unit) for c in counts} == {(POINTS, "points")}
    done = [c.done for c in counts]
    assert done == sorted(done) and done[-1] == POINTS


def test_a_cancelled_progress_stops_the_run(shortened, images):
    recon, _ = shortened
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        expand_track_views(recon, images, progress=progress)


def test_the_text_form_reads_the_settings_it_is_given():
    assert parse_op_text(OP, "") == {}
    assert parse_op_text(OP, " , ") == {}
    assert parse_op_text(OP, "geometry.min_relative_zncc=0.5") == {
        "geometry": {"min_relative_zncc": 0.5}
    }
    defaults = {"geometry": {"enabled": True, "min_relative_zncc": 0.7}}
    assert op_info(OP)["defaults"] == defaults
    assert (
        parse_op_text(OP, "geometry.enabled=on, geometry.min_relative_zncc=0.7")
        == defaults
    )


@pytest.mark.parametrize(
    "text, says",
    [
        ("geometry.enabled=off", "`geometry.enabled`: no source of views"),
        ("geometry.min_relative_zncc=2", "`geometry.min_relative_zncc`: 2"),
        ("geometry.min_relative_zncc=high", "`geometry.min_relative_zncc`: "),
        ("geometry.radius=2", "`geometry.radius`: unknown key"),
        ("min_relative_zncc=0.5", "`min_relative_zncc`: unknown key"),
        ("geometry.enabled", "`geometry.enabled`: no value"),
        (
            "geometry.enabled=on,geometry.enabled=on",
            "`geometry.enabled`: given twice",
        ),
    ],
)
def test_the_text_form_refuses_what_the_op_does_not_take(text, says):
    with pytest.raises(ValueError) as raised:
        parse_op_text(OP, text)
    assert says in str(raised.value)


def test_the_help_lists_every_setting_as_the_text_form_reads_it():
    text = op_help(OP)
    assert text.startswith("expand_all_track_views: Expand All Track Views\n")
    keys = [
        line.split("  ")[0]
        for line in text.splitlines()
        if line.startswith("geometry.")
    ]
    assert keys == ["geometry.enabled=on", "geometry.min_relative_zncc=0.7"]
    # Each line is a pair the text form reads, and together they are the
    # defaults.
    assert parse_op_text(OP, ",".join(keys)) == op_info(OP)["defaults"]
