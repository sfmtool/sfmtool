# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops``: running an op of the registry by its id, what
the run gives back and refuses, and what the module says about an op. Prune
Covered Observations is the op that ``run`` takes, so it is the one run here.
"""

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import (
    EditedReconstruction,
    PointMap,
    SfmrReconstruction,
)
from tests.conftest import SEOUL_BULL_GROUND_TRUTH

PRUNE = "prune_covered_observations"

# Settings that retire observations and drop points of the ground truth.
WIDE = {"footprint_fraction": 2.0, "ratio": 1.5}


@pytest.fixture(scope="module")
def ground_truth():
    """Read in place from the checked-in ground truth, never written."""
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


@pytest.fixture
def edited(ground_truth):
    return EditedReconstruction(ground_truth)


def test_a_run_gives_everything_by_name(edited):
    before = edited.point_count
    done = ops.run(PRUNE, edited, WIDE)
    assert isinstance(done, ops.OpRun)
    assert done.changed is True
    assert isinstance(done.reconstruction, EditedReconstruction)
    assert done.reconstruction.point_count == done.values["points_after"] < before
    assert isinstance(done.map, PointMap)
    retired = done.values["census"]["rows_removed"]
    total = done.values["observations_before"]
    assert done.outcome.startswith(f"{retired} of {total} observations retired")
    assert done.label("bull") == "Pruned covered observations in bull"
    assert repr(done).startswith("OpRun(changed=True, outcome=")
    # The input is not changed.
    assert edited.point_count == before


def test_the_map_leads_from_the_input_as_it_was_given(edited):
    """Through pending edits: a deleted point leads nowhere, and every other
    point leads to the one at its position or, where dropped, nowhere."""
    edited.delete_point(0)
    done = ops.run(PRUNE, edited, WIDE)
    assert done.map.forward(0) is None
    assert done.reconstruction.deleted_count == 0
    led = 0
    for old in range(1, edited.index_bound):
        new = done.map.forward(old)
        if new is not None:
            np.testing.assert_array_equal(
                done.reconstruction.point(new)["position"],
                edited.point(old)["position"],
            )
            led += 1
    assert led == done.reconstruction.point_count


def test_an_unchanged_run_gives_the_inputs_value_with_its_pending_edits(edited):
    edited.delete_point(3)
    done = ops.run(PRUNE, edited, {"ratio": 1e9})
    assert done.changed is False
    assert done.outcome == "no effect, no observation is covered by a finer one"
    assert done.reconstruction.is_deleted(3)
    assert done.reconstruction.base_point_count == edited.base_point_count
    assert done.map.forward(5) == 5
    # An object of its own, so an edit of it does not reach the input.
    done.reconstruction.delete_point(4)
    assert not edited.is_deleted(4)


def test_a_run_from_inside_an_edit_of_the_reconstruction_is_an_error(edited):
    """The reconstruction cannot be read while a method is changing it."""

    class Runs:
        def __float__(self):
            ops.run(PRUNE, edited)
            return 1.0

    record = edited.point(3) | {"rms_reprojection_error": Runs()}
    with pytest.raises(RuntimeError, match="mutably borrowed"):
        edited.add_point(record)


@pytest.mark.parametrize("params", [None, {}, {"ratio": 2}])
def test_settings_left_out_are_the_defaults(edited, params):
    assert (
        ops.run(PRUNE, edited, params).values
        == ops.run(PRUNE, edited, ops.op_info(PRUNE)["defaults"]).values
    )


@pytest.mark.parametrize(
    "params, error, says",
    [
        ({"ratio": 0.5}, ValueError, "`params.ratio`: 0.5 is outside the range"),
        ({"ratio": "big"}, ValueError, "`params.ratio`: expected"),
        ({"min_observations": 0}, ValueError, "`params.min_observations`: 0 is"),
        ({"min_observations": -1}, ValueError, "`params.min_observations`: -1 is"),
        ({"radius": 1}, ValueError, "`params.radius`: unknown key; the keys here"),
        ({"footprint_fraction": 0}, ValueError, "the footprint fraction must be"),
        (3, ValueError, "`params`: expected"),
        ({"ratio": object()}, TypeError, "`params.ratio`"),
    ],
)
def test_a_setting_the_op_does_not_take_is_refused_first(edited, params, error, says):
    """Before the run starts, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    with pytest.raises(error) as raised:
        ops.run(PRUNE, edited, params, progress=progress)
    assert says in str(raised.value)


def test_an_id_that_names_no_op_is_refused_with_the_ids(edited):
    for call in (
        lambda: ops.run("prune", edited),
        lambda: ops.op_info("prune"),
        lambda: ops.op_help("prune"),
        lambda: ops.parse_op_text("prune", ""),
    ):
        with pytest.raises(ValueError, match='unknown op "prune"') as raised:
            call()
        assert all(op_id in str(raised.value) for op_id in ops.OPS)


@pytest.mark.parametrize(
    "op_id, needs",
    [
        (
            "grown_plane_normal",
            "a track and a reconstruction and reads the photographs",
        ),
        ("refine_all_normals", "a reconstruction and reads the photographs"),
    ],
)
def test_an_op_that_needs_more_than_a_reconstruction_is_refused(edited, op_id, needs):
    # Before its settings are read.
    with pytest.raises(ValueError) as raised:
        ops.run(op_id, edited, {"no_such_setting": 1})
    assert f"the op {op_id} takes {needs}, and" in str(raised.value)
    assert "use the function of sfmtool.bench" in str(raised.value)


def test_the_progress_receives_the_ops_phases(edited):
    events = []
    progress = Progress(on_event=events.append)
    ops.run(PRUNE, edited, WIDE, progress=progress)
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert len(entered) >= 2
    assert [p.name for p in progress.collected().phases()]


def test_a_cancelled_progress_stops_the_run(edited):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        ops.run(PRUNE, edited, progress=progress)


def test_an_event_handler_that_raises_stops_the_run(edited):
    def refuse(_event):
        raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        ops.run(PRUNE, edited, progress=Progress(on_event=refuse))


def test_op_info_says_what_an_op_takes_and_reads():
    info = ops.op_info(PRUNE)
    assert info["id"] == PRUNE
    assert info["title"] == "Prune Covered Observations"
    assert info["doc"].startswith("Retire every observation")
    assert [(i["name"], i["type"]) for i in info["inputs"]] == [
        ("reconstruction", "reconstruction")
    ]
    assert info["reads"] == {}
    assert info["defaults"] == {
        "footprint_fraction": 1.0,
        "ratio": 2.0,
        "min_fine_radius_px": 1.0,
        "min_observations": 2,
    }
    assert ops.op_info("refine_all_normals")["reads"] == {"photographs": "observed"}
    assert ops.op_info("expand_all_track_views")["reads"] == {"photographs": "all"}
    assert [i["type"] for i in ops.op_info("grown_plane_normal")["inputs"]] == [
        "track",
        "reconstruction",
    ]


def test_the_help_lists_every_setting_as_the_text_form_reads_it():
    text = ops.op_help(PRUNE)
    assert text.startswith(f"{PRUNE}: Prune Covered Observations\nRetire every")
    assert "Good for:" not in text
    pairs = [
        line.split("  ")[0]
        for line in text.splitlines()
        if line.split("=")[0] in ops.op_info(PRUNE)["defaults"]
    ]
    assert ops.parse_op_text(PRUNE, ",".join(pairs)) == ops.op_info(PRUNE)["defaults"]
    assert "\nGood for: " in ops.op_help("grown_plane_normal")


def test_the_text_form_gives_only_the_settings_it_holds():
    assert ops.parse_op_text(PRUNE, "") == {}
    assert ops.parse_op_text(PRUNE, " , ") == {}
    assert ops.parse_op_text(PRUNE, "ratio=3, min_observations=4") == {
        "ratio": 3.0,
        "min_observations": 4,
    }
    assert ops.parse_op_text(
        "expand_all_track_views", "geometry.min_relative_zncc=0.5"
    ) == {"geometry": {"min_relative_zncc": 0.5}}


@pytest.mark.parametrize(
    "text, says",
    [
        ("ratio=0.5", "`ratio`: 0.5 is outside the range"),
        ("radius=1", "`radius`: unknown key"),
        ("ratio=2,ratio=3", "`ratio`: given twice"),
        ("footprint_fraction=0", "the footprint fraction must be finite"),
    ],
)
def test_the_text_form_refuses_what_the_op_does_not_take(text, says):
    with pytest.raises(ValueError) as raised:
        ops.parse_op_text(PRUNE, text)
    assert says in str(raised.value)


class TestPruneCoveredObservations:
    """The bulk edit: a coarse observation handed over to the finer feature."""

    @pytest.fixture
    def embedded(self, embedded_base):
        return EditedReconstruction(embedded_base)

    def test_a_value_with_no_patch_frames_is_refused(self, seoul_bull_sfmr_only):
        # The stored reconstruction is sift_files, whose points carry no patch
        # frame for a footprint to be read off.
        plain = EditedReconstruction(SfmrReconstruction.load(seoul_bull_sfmr_only))
        if plain.columns["patch_frames"]:
            pytest.skip("this reconstruction carries patch frames")
        with pytest.raises(ValueError, match="patch frame"):
            ops.run(PRUNE, plain)

    def test_an_unusable_footprint_fraction_is_refused(self, embedded):
        with pytest.raises(ValueError, match="footprint fraction"):
            ops.run(PRUNE, embedded, {"footprint_fraction": 0.0})

    def test_the_report_accounts_for_every_row(self, embedded):
        before = embedded.materialize()[0]
        report = ops.run(PRUNE, embedded).values

        census = report["census"]
        assert census["rows"] == before.observation_count
        assert report["observations_before"] == before.observation_count
        assert report["points_before"] == before.point_count
        assert (
            report["observations_before"] - report["observations_after"]
            == census["rows_removed"]
        )
        assert (
            report["points_before"] - report["points_after"]
            == census["owners_dropped_all_covered"] + census["owners_dropped_by_sweep"]
        )
        assert census["pairs_finer"] <= census["pairs_contained"]
        assert census["rows_flagged"] <= census["rows_removed"]
        # The bands account for every row that projected to a radius, and the
        # retirements inside them are the rule's own.
        rows = sum(band["rows"] for band in report["bands"])
        assert rows == census["rows"] - report["degenerate_rows"]
        assert (
            sum(band["rows_retired"] for band in report["bands"])
            == census["rows_flagged"]
        )
        assert [band["band"] for band in report["bands"]] == sorted(
            band["band"] for band in report["bands"]
        )

    def test_the_default_footprint_is_the_whole_patch(self, embedded):
        # The default reaches the whole projected patch: a call that names no
        # fraction retires what fraction 1 retires, and more than a half does
        # on this capture.
        default = ops.run(PRUNE, embedded).values
        whole = ops.run(PRUNE, embedded, {"footprint_fraction": 1.0}).values
        half = ops.run(PRUNE, embedded, {"footprint_fraction": 0.5}).values
        assert default["observations_after"] == whole["observations_after"]
        assert default["points_after"] == whole["points_after"]
        assert default["observations_after"] < half["observations_after"]

    def test_a_prune_that_retires_nothing_hands_the_value_back(self, embedded):
        # No feature is a billion times finer than another, so the scale test
        # passes no pair wherever the features sit. A small
        # footprint alone does not promise that: two detections of one corner
        # at different scales sit at almost the same pixel.
        done = ops.run(PRUNE, embedded, {"ratio": 1e9})
        after, report = done.reconstruction, done.values
        assert done.changed is False
        assert report["changed"] is False
        assert report["census"]["rows_removed"] == 0
        assert report["points_after"] == report["points_before"]
        assert after.point_count == embedded.point_count

    def test_a_prune_that_bites_shortens_tracks_and_moves_no_point(self, embedded):
        before = embedded.materialize()[0]
        # Wide enough that the capture's own features cover one another.
        done = ops.run(PRUNE, embedded, {"footprint_fraction": 4.0})
        after, report = done.reconstruction, done.values
        assert done.changed is True
        assert report["changed"] is True
        assert report["census"]["rows_removed"] > 0

        value = after.materialize()[0]
        assert value.observation_count == report["observations_after"]
        assert value.point_count == report["points_after"]
        assert value.image_count == before.image_count
        assert value.image_names == before.image_names
        # A bulk edit: a whole new base with no overlay on it.
        assert after.deleted_count == 0
        # Every surviving point kept its position, and the map says where it
        # went; nothing was re-solved.
        point_map = done.map
        survivors = [
            (old, point_map.forward(old))
            for old in range(before.point_count)
            if point_map.forward(old) is not None
        ]
        assert len(survivors) == value.point_count
        old_rows = np.array([old for old, _ in survivors])
        new_rows = np.array([new for _, new in survivors])
        np.testing.assert_array_equal(
            value.positions[new_rows], before.positions[old_rows]
        )
        # The survivors kept their order, which is the whole of what a prune
        # does to the indexing.
        np.testing.assert_array_equal(new_rows, np.arange(len(new_rows)))
        # This object is untouched.
        assert embedded.materialize()[0].observation_count == before.observation_count

    def test_held_points_keep_every_observation(self, embedded):
        """A point the value holds is never retired, and still covers."""
        before = embedded.materialize()[0]
        free = ops.run(PRUNE, embedded, {"footprint_fraction": 4.0})
        free_report = free.values
        assert free_report["changed"] is True
        assert free_report["protected_rows"] == 0, "nothing is pinned yet"

        # Hold the ten longest tracks, which are the ones with the most rows to
        # lose, and prune the same way again.
        longest = np.argsort(before.observation_counts)[-10:]
        constraints = np.zeros(before.point_count, dtype=np.uint8)
        constraints[longest] = 2  # held
        pinned = EditedReconstruction(
            before.clone_with_changes(
                point_constraints=constraints,
                constraint_distances=np.full(before.point_count, np.nan),
                constraint_reference_images=np.full(
                    before.point_count, 0xFFFFFFFF, dtype=np.uint32
                ),
            )
        )
        pinned_run = ops.run(PRUNE, pinned, {"footprint_fraction": 4.0})
        report = pinned_run.values

        expected = int(before.observation_counts[longest].sum())
        assert report["protected_rows"] == expected
        assert report["census"]["rows_spared"] == report["protected_rows_spared"]
        assert report["protected_rows_spared"] > 0, (
            "pinning the longest tracks spared nothing, so the case is untested"
        )
        # Sparing can only keep rows, never retire more.
        assert report["census"]["rows_flagged"] < free_report["census"]["rows_flagged"]
        assert free.reconstruction.point_count <= pinned_run.reconstruction.point_count
