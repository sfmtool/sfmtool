# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops``: running an op of the registry by its id, what
the run gives back and refuses, the photographs it reads for an op, and what
the module says about an op. Most runs are of Prune Covered Observations, the
cheapest; the runs that read photographs are of the two ops that do.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.fileio import read_image_rgb, write_image_rgb
from sfmtool.patches import ImagePyramidSet
from sfmtool.photographs import PhotographCache
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import (
    EditedReconstruction,
    PointMap,
    SfmrReconstruction,
)
from sfmtool.workspace import WorkspaceCache
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    with_shortened_tracks,
)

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


def test_an_unchanged_run_gives_the_inputs_value(edited):
    done = ops.run(PRUNE, edited, {"ratio": 1e9})
    assert done.changed is False
    assert done.outcome == "no effect, no observation is covered by a finer one"
    assert done.label("bull") == f"Pruned covered observations in bull: {done.outcome}"
    assert done.reconstruction.point_count == edited.point_count
    assert done.map.forward(5) == 5
    # An object of its own, so an edit of it does not reach the input.
    done.reconstruction.delete_point(4)
    assert not edited.is_deleted(4)


def test_a_run_that_changes_nothing_merges_pending_edits(edited):
    """The result is another reconstruction, so ``changed`` is true, and the
    outcome says that the run itself found nothing to do."""
    edited.delete_point(3)
    done = ops.run(PRUNE, edited, {"ratio": 1e9})
    assert done.changed is True
    assert done.values["changed"] is False
    assert done.outcome == "no effect, no observation is covered by a finer one"
    out = done.reconstruction
    assert out.base_point_count == out.point_count == edited.point_count
    assert [done.map.forward(i) for i in (2, 3, 5)] == [2, None, 4]
    np.testing.assert_array_equal(
        out.materialize()[0].positions_xyzw, edited.materialize()[0].positions_xyzw
    )
    # The input keeps its edit pending.
    assert edited.is_deleted(3)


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


def test_an_op_that_takes_a_track_is_refused(edited):
    # Before its settings are read.
    with pytest.raises(ValueError) as raised:
        ops.run("grown_plane_normal", edited, {"no_such_setting": 1})
    assert "the op grown_plane_normal takes a track and a reconstruction, and" in str(
        raised.value
    )
    assert "use the function of sfmtool.bench" in str(raised.value)


REFINE = "refine_all_normals"
EXPAND = "expand_all_track_views"

# The cheapest settings of each op that reads photographs.
READING_OPS = {REFINE: {"normal": {"op": "grown_plane_normal"}}, EXPAND: {}}

# The same with no SIFT index, whose phases come before those of the photographs.
WITHOUT_INDEX = {**READING_OPS, EXPAND: {"sift_index": {"enabled": False}}}


@pytest.fixture
def few(tmp_path):
    """Six points of the ground truth, an observation taken out of three tracks,
    in a workspace of their own, which holds copies of the photographs, and an
    image that none of the points observes."""
    for name in (".sfm-workspace.json", SEOUL_BULL_GROUND_TRUTH.name):
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    whole = SfmrReconstruction.load(str(tmp_path / SEOUL_BULL_GROUND_TRUTH.name))
    # The tests delete and overwrite photographs in this workspace, so it must
    # not be the checked-in one.
    assert Path(whole.workspace_dir).samefile(tmp_path)
    for name in whole.image_names:
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    recon, _ = with_shortened_tracks(whole)
    unobserved = set(range(recon.image_count)) - set(recon.track_image_indexes.tolist())
    assert unobserved, "test setup: an image no point observes"
    return recon, min(unobserved)


def _photograph(recon, image, tmp_path):
    """The file of a photograph, which is one of the copies in ``tmp_path``."""
    path = tmp_path / recon.image_names[image]
    assert path.samefile(Path(recon.workspace_dir) / recon.image_names[image])
    return path


@pytest.mark.parametrize("op_id", READING_OPS)
def test_the_photographs_are_the_same_wherever_they_come_from(few, op_id):
    """Read from the workspace, read through the caller's cache, given as arrays
    and given as a set: one answer."""
    recon, _ = few
    arrays = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    cache = WorkspaceCache(recon.workspace_dir)
    results = [
        ops.run(op_id, EditedReconstruction(recon), READING_OPS[op_id], **source)
        for source in (
            {},
            {"cache": cache},
            {"images": arrays},
            {"images": ImagePyramidSet.read(recon)},
        )
    ]
    # The run read through the cache it was given.
    assert cache.photographs.stats()["decodes"] > 0
    first = results[0]
    assert first.changed
    for other in results[1:]:
        assert other.values == first.values
        assert other.outcome == first.outcome
        for column in ("normals", "keypoints_xy", "track_image_indexes", "colors"):
            np.testing.assert_array_equal(
                getattr(other.reconstruction.materialize()[0], column),
                getattr(first.reconstruction.materialize()[0], column),
            )


def test_an_op_reads_only_the_photographs_it_needs(few, tmp_path):
    """Refine All Normals reads those of the images a point observes, so the
    file of another image need not exist and is not read; Expand All Track Views
    reads every image's."""
    recon, unobserved = few
    observed = len(set(recon.track_image_indexes.tolist()))
    cache = WorkspaceCache(recon.workspace_dir)
    whole = ops.run(REFINE, EditedReconstruction(recon), READING_OPS[REFINE])
    _photograph(recon, unobserved, tmp_path).unlink()
    done = ops.run(
        REFINE, EditedReconstruction(recon), READING_OPS[REFINE], cache=cache
    )
    assert done.values == whole.values
    assert cache.photographs.stats()["decodes"] == observed < recon.image_count
    with pytest.raises(FileNotFoundError, match=recon.image_names[unobserved]):
        ops.run(EXPAND, EditedReconstruction(recon))


def test_a_deleted_points_photographs_are_not_read(few):
    """The images read are those of the points the input holds, its pending
    edits included."""
    recon, _ = few
    edited = EditedReconstruction(recon)
    points = np.asarray(recon.track_point_indexes)
    images = np.asarray(recon.track_image_indexes)
    kept = int(np.argmin(np.asarray(recon.observation_counts)))
    for point in set(points.tolist()) - {kept}:
        edited.delete_point(point)
    cache = WorkspaceCache(recon.workspace_dir)
    ops.run(REFINE, edited, READING_OPS[REFINE], cache=cache)
    decodes = cache.photographs.stats()["decodes"]
    assert decodes == np.count_nonzero(points == kept)
    assert decodes < len(set(images.tolist()))


def test_the_photographs_are_read_after_the_input_is_checked(few, tmp_path):
    """With no photograph to read, the settings and the reconstruction are
    still refused in the op's words."""
    recon, _ = few
    for image in range(recon.image_count):
        _photograph(recon, image, tmp_path).unlink()
    edited = EditedReconstruction(recon)
    with pytest.raises(ValueError, match="`params.normal.op`: unknown op"):
        ops.run(REFINE, edited, {"normal": {"op": "wide"}})
    with pytest.raises(
        ops.OpRefusedError, match=r"^`params.point_indexes\[0\]`: .* no point 9"
    ):
        ops.run(REFINE, edited, {"point_indexes": [9]})
    for op_id in READING_OPS:
        with pytest.raises(FileNotFoundError):
            ops.run(op_id, edited)


@pytest.mark.parametrize("resolution", [1000, 900])
def test_a_run_too_large_for_memory_is_refused(few, resolution):
    """At 1000 the check refuses it, taking the photographs to be grey; at 900
    only the run does, which knows that they are in colour."""
    recon, _ = few
    settings = {"resolution": resolution, "read_half_extents": 8}
    normal = {"op": "masked_plane_normal", "params": settings}
    cache = WorkspaceCache(recon.workspace_dir)
    with pytest.raises(ops.OpRefusedError, match="`resolution` is too large"):
        ops.run(REFINE, EditedReconstruction(recon), {"normal": normal}, cache=cache)
    # Each refusal comes from the side of the limit it is here for.
    assert (cache.photographs.stats()["decodes"] > 0) == (resolution == 900)


def test_only_what_the_op_refuses_is_an_op_refused_error(few, tmp_path):
    """A ``ValueError`` too, so a caller that catches that one catches both."""
    assert issubclass(ops.OpRefusedError, ValueError)
    recon, _ = few
    edited = EditedReconstruction(recon)
    no_frames = EditedReconstruction(recon.clone_with_changes(patches=None))
    for refused in (
        lambda: ops.run(PRUNE, edited, {"ratio": 0.5}),
        lambda: ops.run(PRUNE, edited, {"footprint_fraction": 0}),
        lambda: ops.run(PRUNE, no_frames),
        lambda: ops.parse_op_text(PRUNE, "radius=1"),
        lambda: ops.parse_op_text(REFINE, "wide", setting="normal"),
    ):
        with pytest.raises(ops.OpRefusedError):
            refused()

    pyramids = ImagePyramidSet.read(recon)
    cache = WorkspaceCache(recon.workspace_dir)
    image = int(recon.track_image_indexes[0])
    photograph = _photograph(recon, image, tmp_path)
    write_image_rgb(photograph, np.zeros((8, 6, 3), np.uint8))
    for failed, says in (
        (lambda: ops.run("no_such_op", edited), "unknown op"),
        (
            lambda: ops.run(EXPAND, edited, images=pyramids, cache=cache),
            "not both",
        ),
        (lambda: ops.run(EXPAND, edited), "is 6x8 but its camera is"),
    ):
        with pytest.raises(ValueError, match=says) as raised:
            failed()
        assert type(raised.value) is ValueError
    photograph.unlink()
    with pytest.raises(FileNotFoundError):
        ops.run(EXPAND, edited)


def test_a_photograph_that_is_not_its_cameras_size_is_refused(few, tmp_path):
    recon, _ = few
    image = int(recon.track_image_indexes[0])
    write_image_rgb(_photograph(recon, image, tmp_path), np.zeros((8, 6, 3), np.uint8))
    for op_id in READING_OPS:
        with pytest.raises(ValueError, match=f"image {image} is 6x8 but its camera is"):
            ops.run(op_id, EditedReconstruction(recon))


@pytest.mark.parametrize("op_id", [*READING_OPS, PRUNE])
def test_images_and_cache_are_taken_and_refused_alike_by_every_op(few, op_id):
    """Also by an op that reads neither: no caller has to know which do."""
    recon, _ = few
    edited = EditedReconstruction(recon)
    images = ImagePyramidSet.read(recon)
    cache = WorkspaceCache(recon.workspace_dir)
    # Without the SIFT index, which a run given `images` does not build.
    settings = {PRUNE: WIDE, EXPAND: {"sift_index": {"enabled": False}}}.get(
        op_id, READING_OPS[REFINE]
    )
    given = ops.run(op_id, edited, settings, images=images)
    assert given.values == ops.run(op_id, edited, settings, cache=cache).values
    with pytest.raises(ValueError, match="not both"):
        ops.run(op_id, edited, settings, images=images, cache=cache)
    with pytest.raises(ValueError, match="images"):
        ops.run(op_id, edited, settings, images=[])


def test_a_photograph_cache_is_not_a_workspace_cache(few):
    recon, _ = few
    says = "'PhotographCache' object is not an instance of 'WorkspaceCache'"
    for run in (
        lambda cache: ops.run(PRUNE, EditedReconstruction(recon), cache=cache),
        lambda cache: ops.prune_covered_observations(
            EditedReconstruction(recon), cache=cache
        ),
    ):
        with pytest.raises(TypeError, match=says):
            run(PhotographCache())


def test_a_cache_of_another_workspace_is_refused(few, tmp_path_factory):
    recon, _ = few
    cache = WorkspaceCache(tmp_path_factory.mktemp("other"))
    for op_id, settings in READING_OPS.items():
        with pytest.raises(ValueError, match="workspace") as raised:
            ops.run(op_id, EditedReconstruction(recon), settings, cache=cache)
        assert type(raised.value) is ValueError
    assert cache.photographs.stats()["misses"] == 0


@pytest.mark.parametrize("op_id", READING_OPS)
def test_what_the_cache_cannot_answer_an_op_is_its_exception(few, tmp_path, op_id):
    """An op asks the cache inside its run. What the cache cannot answer is the
    exception that reading the photographs raises anywhere else, is no refusal of
    the op, and comes before the run works on a point."""
    recon, _ = few
    image = int(recon.track_image_indexes[0])
    name = recon.image_names[image]
    photograph = _photograph(recon, image, tmp_path)

    def failure(**source):
        entered = []

        def collect(event):
            if isinstance(event, Event.Enter):
                entered.append(event.phase)

        progress = Progress(on_event=collect)
        with pytest.raises(Exception) as raised:
            getattr(ops, op_id)(
                EditedReconstruction(recon),
                **WITHOUT_INDEX[op_id],
                progress=progress,
                **source,
            )
        assert entered == ["decode images"]
        return type(raised.value), str(raised.value)

    error, says = failure(cache=WorkspaceCache(tmp_path / ".sfm-elsewhere"))
    assert error is ValueError and "workspace" in says
    write_image_rgb(photograph, np.zeros((8, 6, 3), np.uint8))
    error, says = failure()
    assert error is ValueError and f"image {image} is 6x8 but its camera is" in says
    photograph.write_bytes(b"no photograph")
    error, says = failure()
    assert error is OSError and name in says
    photograph.unlink()
    error, says = failure()
    assert error is FileNotFoundError and name in says


def test_runs_on_one_cache_decode_each_photograph_once(few):
    recon, _ = few
    cache = WorkspaceCache(recon.workspace_dir)
    for op_id, settings in READING_OPS.items():
        ops.run(op_id, EditedReconstruction(recon), settings, cache=cache)
    stats = cache.photographs.stats()
    assert stats["decodes"] == stats["photographs_decoded"] == recon.image_count


@pytest.mark.parametrize("op_id", READING_OPS)
def test_an_op_reports_its_load_and_can_be_cancelled_in_it(few, op_id):
    """The run has the phase, with its count of images, whether it reads files or
    is given ``images``, and its note says which."""
    recon, _ = few
    observed = len(set(recon.track_image_indexes.tolist()))
    images = {REFINE: observed, EXPAND: recon.image_count}[op_id]
    settings = WITHOUT_INDEX[op_id]
    given = ImagePyramidSet.read(recon)
    stages = {REFINE: "refine normals", EXPAND: "expand track views"}
    for source, found in (
        ({}, f"{images} read from disk, 0 reused"),
        ({"images": given}, f"0 read from disk, {images} reused"),
    ):
        events = []
        progress = Progress(on_event=events.append)
        ops.run(
            op_id, EditedReconstruction(recon), settings, progress=progress, **source
        )
        entered = [e.phase for e in events if isinstance(e, Event.Enter)]
        stage = stages[op_id]
        assert entered == ["decode images", stage, "write back", "read regions"]
        counts = [e for e in events if isinstance(e, Event.Count)]
        counts = [(c.done, c.total) for c in counts if c.unit == "images"]
        assert counts[-1] == (images, images)
        load = progress.collected().phases()[0]
        assert load.name == "decode images"
        assert load.note.startswith(f"{found} from the cache, cache "), load.note

    entered = []
    progress = None

    def cancel_in_the_read(event):
        if isinstance(event, Event.Enter):
            entered.append(event.phase)
        progress.cancel()

    progress = Progress(on_event=cancel_in_the_read)
    with pytest.raises(InterruptedError):
        ops.run(op_id, EditedReconstruction(recon), settings, progress=progress)
    assert entered == ["decode images"]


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


def test_op_info_says_what_an_op_takes():
    info = ops.op_info(PRUNE)
    assert info["id"] == PRUNE
    assert info["title"] == "Prune Covered Observations"
    assert info["doc"].startswith("Retire every observation")
    assert [(i["name"], i["type"]) for i in info["inputs"]] == [
        ("reconstruction", "reconstruction")
    ]
    assert set(info) == {"id", "title", "doc", "inputs", "defaults"}
    assert info["defaults"] == {
        "footprint_fraction": 1.0,
        "ratio": 2.0,
        "min_fine_radius_px": 1.0,
        "min_observations": 2,
    }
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
