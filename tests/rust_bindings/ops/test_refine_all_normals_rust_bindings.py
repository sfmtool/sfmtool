# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the op Refine All Normals run by ``sfmtool.ops.run``: every finite
point of a reconstruction, or the points of a list, turned to its masked-plane
normal, the default, or its grown-plane normal, and written back as one new
value. Most of the tests run the grown-plane normal, the cheapest.

They run on the seoul_bull ground truths and their photographs. The ground
truths are read in place and never written, so one load serves the module.
The run over every point that several tests read is over a sample of the
ground truth's points (:func:`_sample`): no point's step reads another
point's answer, so each point gets the answer a run over all 280 gives it.
"""

import signal
import threading
import time

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.fileio import read_image_rgb, read_sfmr, verify_sfmr
from sfmtool.geometry import RotQuaternion
from sfmtool.patches import ImagePyramidSet
from sfmtool.photographs import PhotographCache
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    SEOUL_BULL_POINT_STEP,
    every_nth_point,
    points_with_a_patch_surface,
    refine_all_normals,
)
from tests.rust_bindings.bench.test_bench_normal_rust_bindings import (
    WEAK_TURN_POINT,
)

OP = "refine_all_normals"

NORMAL_OPS = ("masked_plane_normal", "grown_plane_normal")

OUTCOMES = {
    "turned",
    "none_joined",
    "weak_turn",
    "not_refined",
    "no_bitmap",
    "at_infinity",
    "not_asked",
}


def _word(point):
    """What happened to a point of the values: its outcome's kind, or why its
    normal was left unchanged."""
    outcome = point["outcome"]
    if outcome["kind"] == "left_unchanged":
        return outcome["value"]["kind"]
    return outcome["kind"]


def _load():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


def _sample():
    """Every eighth point of the ground truth (``SEOUL_BULL_POINT_STEP``): 35
    points, 88, 96 and 192 of them at infinity. A run over every one of them
    costs about an eighth of one over all 280, and meets the outcomes turned,
    low-confidence, no view joined (point 40, whose views' whole-grid scores
    are at most 0.27 against the floor of 0.5) and at infinity. None of
    them is a weak turn, so
    :func:`test_a_large_turn_on_weak_evidence_keeps_its_normal` runs on a point
    that is one."""
    return every_nth_point(_load(), SEOUL_BULL_POINT_STEP)


@pytest.fixture(scope="module")
def ground_truth():
    return _load()


@pytest.fixture(scope="module")
def sample():
    return _sample()


@pytest.fixture(scope="module")
def images(ground_truth):
    """The ground truth's photographs, one per image."""
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in ground_truth.image_names]


@pytest.fixture(scope="module")
def refined(sample, images):
    return refine_all_normals(sample, images, normal="grown_plane_normal")


def test_a_refinement_turns_normals_and_moves_no_point_or_keypoint(sample, refined):
    out, report = refined
    assert isinstance(out, SfmrReconstruction)
    assert out.point_count == sample.point_count
    for column in ("track_image_indexes", "track_point_indexes"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out, column)), np.asarray(getattr(sample, column))
        )
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(sample.positions_xyzw)
    )
    np.testing.assert_array_equal(
        np.asarray(out.keypoints_xy), np.asarray(sample.keypoints_xy)
    )
    # A point turned and rewritten has a new normal; every other point keeps
    # the one it had.
    before = np.asarray(sample.normals)
    after = np.asarray(out.normals)
    rewritten = [
        p["index"]
        for p in report["points"]
        if _word(p) == "turned" and not p["outcome"]["unchanged"]
    ]
    assert rewritten
    assert not np.allclose(after[rewritten], before[rewritten])
    kept = np.ones(sample.point_count, dtype=bool)
    kept[rewritten] = False
    np.testing.assert_array_equal(after[kept], before[kept])
    # The value the run was handed is as it was loaded.
    np.testing.assert_array_equal(before, np.asarray(_sample().normals))


def test_the_report_holds_one_status_per_point_and_counts_them(sample, refined):
    _, report = refined
    points = report["points"]
    assert [p["index"] for p in points] == list(range(sample.point_count))
    outcomes = [_word(p) for p in points]
    assert set(outcomes) <= OUTCOMES
    for word in ("turned", "none_joined", "weak_turn", "at_infinity", "not_asked"):
        assert report[word] == outcomes.count(word), word
    # The sample meets each of these outcomes, so the checks below read a
    # status of each.
    for word in ("none_joined", "at_infinity", "low_confidence"):
        assert report[word] >= 1, word
    assert report["kept"] == outcomes.count("not_refined") + outcomes.count("no_bitmap")
    assert report["not_asked"] == 0
    assert report["at_infinity"] == sample.infinity_point_count
    assert report["read"] == sample.point_count - report["at_infinity"]
    assert report["read"] == (
        report["turned"] + report["none_joined"] + report["weak_turn"] + report["kept"]
    )
    assert report["turned"] * 10 >= report["read"] * 8, report["read"]

    turned = [p["outcome"] for p in points if _word(p) == "turned"]
    assert report["unchanged"] == sum(o["unchanged"] for o in turned)
    assert report["low_confidence"] == sum(o["by"]["low_confidence"] for o in turned)
    assert all(o["by"]["joined"] >= 1 for o in turned)
    assert report["median_turn_deg"] == pytest.approx(
        np.median([o["turn_deg"] for o in turned])
    )


def test_a_turned_points_agreement_is_a_finite_score(refined):
    _, report = refined
    agreements = [
        p["outcome"]["by"]["agreement"]
        for p in report["points"]
        if _word(p) == "turned"
    ]
    assert agreements
    assert all(np.isfinite(a) and -1.0 <= a <= 1.0 for a in agreements)
    assert report["mean_agreement"] == pytest.approx(np.mean(agreements))


def test_a_large_turn_on_weak_evidence_keeps_its_normal(ground_truth, images):
    out, report = refine_all_normals(
        ground_truth,
        images,
        normal="grown_plane_normal",
        point_indexes=[WEAK_TURN_POINT],
    )
    status = report["points"][WEAK_TURN_POINT]
    assert set(status) == {"index", "outcome", "surface_discarded"}
    assert status["outcome"]["kind"] == "left_unchanged"
    why = status["outcome"]["value"]
    assert set(why) == {"kind", "turn_deg", "agreement"}
    assert why["kind"] == "weak_turn"
    assert why["turn_deg"] >= 70.0
    assert report["read"] == report["weak_turn"] == 1
    assert report["turned"] == report["none_joined"] == report["kept"] == 0
    # The point is left as it was, and so is every point not asked for.
    np.testing.assert_array_equal(
        np.asarray(out.normals), np.asarray(ground_truth.normals)
    )


def test_a_list_of_points_refines_those_and_leaves_the_rest(sample, images, refined):
    _, full = refined
    finite = np.flatnonzero(~np.asarray(sample.point_is_at_infinity))
    at_infinity = int(np.flatnonzero(np.asarray(sample.point_is_at_infinity))[0])
    listed = [int(finite[3]), int(finite[10]), at_infinity, int(finite[3])]

    out, report = refine_all_normals(
        sample, images, normal="grown_plane_normal", point_indexes=listed
    )
    asked = set(listed)
    assert report["not_asked"] == sample.point_count - len(asked)
    assert report["at_infinity"] == 1
    assert report["read"] == 2
    for p in report["points"]:
        if p["index"] in asked:
            # A listed point gets the answer a run over every point gives it.
            assert p == full["points"][p["index"]]
        else:
            assert p["outcome"] == {"kind": "not_asked"}
    before = np.asarray(sample.normals)
    after = np.asarray(out.normals)
    unlisted = np.ones(sample.point_count, dtype=bool)
    unlisted[list(asked)] = False
    np.testing.assert_array_equal(after[unlisted], before[unlisted])
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(sample.positions_xyzw)
    )

    # An empty list refines nothing.
    _, none = refine_all_normals(sample, images, point_indexes=[])
    assert none["read"] == 0
    assert none["not_asked"] == sample.point_count


def test_a_run_that_writes_nothing_merges_the_pending_edits(sample, images):
    """The map leads each index the caller held to the same point in the merged
    reconstruction, and ``values["points"]`` goes by the indexes there. The
    points asked for are at infinity, which the run skips, one of them behind a
    pending replacement."""
    far = np.flatnonzero(np.asarray(sample.point_is_at_infinity)).tolist()
    edited = EditedReconstruction(sample)
    edited.delete_points([0, 3])
    replacement = edited.replace_point(far[0], edited.point(far[0]))
    live = edited.live_indexes().tolist()
    asked = [far[1], replacement]
    done = ops.run(
        OP,
        edited,
        {"normal": {"op": "grown_plane_normal"}, "point_indexes": asked},
        images=images,
    )
    assert done.changed is True
    assert done.outcome == "0 of 0 finite points turned, 2 points at infinity skipped"
    out = done.reconstruction
    every = list(range(len(live)))
    assert out.base_point_count == len(live)
    assert out.live_indexes().tolist() == every
    led = [done.map.forward(i) for i in live]
    assert sorted(led) == every and led != live
    for old, new in zip(live, led, strict=True):
        np.testing.assert_array_equal(
            out.point(new)["position"], edited.point(old)["position"]
        )
    assert done.map.forward(0) is None and done.map.forward(3) is None
    points = done.values["points"]
    assert [p["index"] for p in points] == every
    skipped = [p["index"] for p in points if _word(p) == "at_infinity"]
    assert skipped == sorted(done.map.forward(i) for i in asked)
    assert {_word(p) for p in points if p["index"] not in skipped} == {"not_asked"}


def test_a_run_that_only_discards_a_surface_changes_the_reconstruction(sample, images):
    """No view joins the plane of the ground truth's point 40, so the grown
    plane turns nothing. Where the point holds a measured patch surface, the run
    discards it and gives a next version; run again on that one, it writes
    nothing."""
    r = 24
    point = 40 // SEOUL_BULL_POINT_STEP
    texels = np.ones((sample.observation_count, r * r), dtype=np.uint8)
    status = np.zeros(sample.point_count, dtype=np.uint8)
    status[point] = 1
    surfaced = sample.clone_with_changes(
        patch_height_codes_y_x=np.zeros((len(status), r, r), dtype=np.int8),
        patch_visibility_y_x_bits=np.packbits(texels, axis=1, bitorder="little"),
        patch_surface_status=status,
    )
    params = {"normal": {"op": "grown_plane_normal"}, "point_indexes": [point]}
    first = ops.run(OP, EditedReconstruction(surfaced), params, images=images)
    assert first.values["turned"] == 0 and first.values["none_joined"] == 1
    assert first.values["discarded_surfaces"] == 1
    assert first.changed is True
    flat = first.reconstruction.materialize()[0]
    assert not np.asarray(flat.patch_surface_status).any()
    # Its normal is written again from the patch frame, which agrees with the
    # stored one to rounding.
    np.testing.assert_allclose(flat.normals, surfaced.normals, rtol=0, atol=1e-6)

    again = ops.run(OP, first.reconstruction, params, images=images)
    assert again.values["none_joined"] == 1
    assert again.values["discarded_surfaces"] == 0
    assert again.changed is False


def test_a_run_it_cannot_do_is_refused(ground_truth, images):
    with pytest.raises(
        ValueError, match="point_indexes.0.`: the reconstruction .* has no point"
    ):
        refine_all_normals(
            ground_truth, images, point_indexes=[ground_truth.point_count]
        )
    with pytest.raises(ValueError, match="images must be parallel"):
        refine_all_normals(ground_truth, images[:-1])


def test_a_point_the_step_refuses_names_the_refusal_and_keeps_its_columns(
    ground_truth, images
):
    # Point 0 keeps only its first observation.
    points = np.asarray(ground_truth.track_point_indexes)
    first = np.flatnonzero(points == 0)[0]
    keep = (points != 0) | (np.arange(len(points)) == first)
    one = ground_truth.clone_with_changes(
        track_image_indexes=np.asarray(ground_truth.track_image_indexes)[keep],
        track_feature_indexes=np.zeros(int(keep.sum()), np.uint32),
        track_point_indexes=points[keep],
        keypoints_xy=np.asarray(ground_truth.keypoints_xy)[keep],
    )

    out, report = refine_all_normals(one, images, point_indexes=[0])
    status = report["points"][0]
    assert status["outcome"] == {
        "kind": "not_refined",
        "error": "too_few_observations",
        "reason": "1 observations are in, and a normal needs two or more",
    }
    assert report["kept"] == 1
    np.testing.assert_array_equal(
        np.asarray(out.normals)[0], np.asarray(one.normals)[0]
    )


def test_the_progress_receives_the_stages_and_the_points_in_order(ground_truth, images):
    """The run reports its load of the photographs, its two stages and what its
    reads cost, a count of points that climbs in
    order to the points refined, each listed point counted once, and its
    totals as an info message; the events reach ``on_event`` on the calling
    thread."""
    finite = np.flatnonzero(~np.asarray(ground_truth.point_is_at_infinity))
    events = []
    progress = Progress(on_event=events.append)
    _, report = refine_all_normals(
        ground_truth,
        images,
        normal="grown_plane_normal",
        point_indexes=finite[:20].tolist() * 2,
        progress=progress,
    )
    counts = [e for e in events if isinstance(e, Event.Count) and e.unit != "images"]
    assert [(c.total, c.unit) for c in counts] == [(20, "points")] * len(counts)
    done = [c.done for c in counts]
    assert done == sorted(set(done)), done
    assert done[-1] == report["read"] == 20
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == [
        "decode images",
        "refine normals",
        "write back",
        "read regions",
    ]
    [message] = [e for e in events if isinstance(e, Event.Message)]
    assert message.level == "info"
    assert message.text.startswith(f"{report['turned']} of 20 finite points turned")
    count = progress.collected().count()
    assert (count.done, count.total, count.unit) == (20, 20, "points")


def test_a_detailed_run_reports_write_back_and_what_its_reads_cost(
    ground_truth, tmp_path
):
    """With detail on, ``write back`` is one of the run's two stages in the
    collected phases, the renders of the points it writes are summed under
    it and none is reported at the top, and the run ends with what its reads
    of the photographs cost. The value holds patch surfaces and the step is
    the masked-plane normal, which measures them, so the write back renders
    and reads the written points again. The photographs are read through
    a cache: reading them decodes each one whole, and the run then reads the
    tiles the cache kept and decodes nothing. Without detail a run reports
    none of it, and writes the same value."""
    surfaced = ground_truth.to_patch_surfaces()
    cache = PhotographCache()
    reading = Progress(detailed=True)
    pyramids = ImagePyramidSet.read(ground_truth, cache=cache, progress=reading)
    images = len(ground_truth.image_names)
    read = {(p.name, p.depth): p for p in reading.collected().phases()}
    assert read["photograph cache", 0].note == f"0 tile reads, {images} whole decodes"
    assert read["whole decodes", 1].note.startswith(f"{images} photographs, ")
    assert ("photograph reads", 0) not in read

    finite = np.flatnonzero(~np.asarray(ground_truth.point_is_at_infinity))
    points = finite[:20].tolist()
    events = []
    progress = Progress(detailed=True, on_event=events.append)
    out, _ = refine_all_normals(
        surfaced, pyramids, point_indexes=points, progress=progress
    )
    phases = progress.collected().phases()
    top = [p.name for p in phases if p.depth == 0]
    assert top == [
        "decode images",
        "refine normals",
        "write back",
        "read regions",
        "photograph reads",
        "photograph cache",
    ]
    assert not [p.name for p in phases if p.depth == 0 and "render" in p.name]
    rows = {}
    path = []
    for p in phases:
        path = path[: p.depth] + [p.name]
        rows["/".join(path)] = p
    # Each render phase of the write back is one row under it, with how many
    # times it ran.
    renders = [
        row
        for path, row in rows.items()
        if path.startswith("write back/render ") and row.depth == 1
    ]
    assert renders
    assert sum(int(row.note.split(" ")[0]) for row in renders) >= 20
    reads = rows["photograph reads"]
    kinds = ("reused regions", "assembled regions", "tile path")
    inside = [
        rows[f"photograph reads/{kind}"]
        for kind in kinds
        if f"photograph reads/{kind}" in rows
    ]
    counts = [int(p.note.split(" ")[0]) for p in inside]
    assert reads.note == f"{sum(counts)} reads"
    assert sum(counts) > 20
    assert reads.duration_s == pytest.approx(sum(p.duration_s for p in inside))
    # Every tile the run read was kept from the read of the photographs.
    kept_reads = rows["photograph cache/kept tiles"].note.split(" reads, ")[0]
    assert rows["photograph cache"].note == f"{kept_reads} tile reads, 0 whole decodes"
    assert int(kept_reads) > 0
    assert "photograph cache/whole decodes" not in rows
    assert "photograph cache/tile misses" not in rows
    assert cache.stats()["decodes"] == images
    said = [e.text for e in events if isinstance(e, Event.Message)]
    assert len([t for t in said if "summed over every read" in t]) == 1

    plain = Progress()
    same, _ = refine_all_normals(
        surfaced, pyramids, point_indexes=points, progress=plain
    )
    assert [p.name for p in plain.collected().phases()] == [
        "decode images",
        "refine normals",
        "write back",
        "read regions",
    ]

    def saved_hash(recon, name):
        recon.save(str(tmp_path / name), operation="test")
        return SfmrReconstruction.load(str(tmp_path / name)).content_xxh128

    assert saved_hash(same, "plain.sfmr") == saved_hash(out, "detailed.sfmr") != ""


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


# A wide read square of many samples cut into small cells, which makes a run
# over every point long beside the time a signal takes to stop it.
_LONG_RUN = {
    "op": "masked_plane_normal",
    "params": {"read_half_extents": 8, "cell_side": 2, "resolution": 48},
}


@pytest.mark.parametrize("given", [True, False], ids=["progress", "no_progress"])
def test_a_signal_stops_the_run_and_its_handlers_exception_is_raised(
    ground_truth, images, given
):
    """A SIGINT raised from another thread a moment into a masked-plane run
    over every point, which takes 15 s on a 32-thread machine, stops it within 0.1 s
    there, with a ``Progress`` or without one: the binding runs Python's signal handlers
    every 50 ms while it waits, and raises what the handler raised. The
    handler is the test's own, so a late signal cannot stop the test
    session."""

    def handler(signum, frame):
        raise _Interrupted

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.3, signal.raise_signal, args=(signal.SIGINT,))
    progress = Progress() if given else None
    started = time.perf_counter()
    try:
        timer.start()
        with pytest.raises(_Interrupted):
            refine_all_normals(
                ground_truth, images, normal=_LONG_RUN, progress=progress
            )
        elapsed = time.perf_counter() - started
    finally:
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)
    # Stopped within a part of one point's step per worker, long before the
    # whole run's end, and before every point was refined.
    assert elapsed < 5.0
    if progress is not None:
        assert progress.is_cancelled
        count = progress.collected().count()
        assert count is None or count.done < ground_truth.point_count


def test_the_masked_plane_normal_runs_that_step_and_reports_its_outcomes(tmp_path):
    """On seoul_bull v02, which holds no patch surface, the masked-plane
    normal, the step a run that names none takes, turns point 2 and reports its Grown Plane stage and its masked fit,
    measures no surface and adds none; no other point is touched. Given
    patch surfaces (every point unmeasured), the same run measures point 2's
    surface, which the returned value holds and a saved file of it
    verifies; the grown plane normal run on that value then discards it."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]

    out, report = refine_all_normals(recon, images, point_indexes=[2])
    turned = report["points"][2]
    outcome = turned["outcome"]
    assert set(outcome) == {"kind", "turn_deg", "unchanged", "by"}
    assert outcome["kind"] == "turned"
    by = outcome["by"]
    assert set(by) == {
        "kind",
        "grown_plane_turned",
        "outcome",
        "masked_rounds",
        "member_cells",
        "sigma_deg",
        "surface",
        "read_by_colour",
    }
    assert by["kind"] == "masked_plane"
    # The colour model calibrates no image, and the colour reading is off.
    assert by["read_by_colour"] is False
    assert by["surface"] is None
    assert report["measured_surfaces"] == 0
    assert by["outcome"] in {
        "converged",
        "converged_reversal",
        "converged_read_back",
        "max_rounds",
        "too_few_cells",
        "no_reference",
    }
    assert by["member_cells"] > 0 and by["sigma_deg"] > 0.0
    assert by["masked_rounds"] > 0
    assert outcome["turn_deg"] > 0.0
    assert report["read"] == 1 and report["turned"] == 1
    assert report["no_masked_fit"] == 0
    assert report["grown_plane_only"] == 0
    before = np.asarray(recon.normals)
    after = np.asarray(out.normals)
    assert not np.allclose(after[2], before[2])
    unturned = np.ones(recon.point_count, dtype=bool)
    unturned[2] = False
    np.testing.assert_array_equal(after[unturned], before[unturned])

    assert recon.patch_surface_status is None
    assert out.patch_surface_status is None

    # The same file holding patch surfaces, every point unmeasured.
    data = read_sfmr(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    has = points_with_a_patch_surface(data)
    r = 24
    bits = np.packbits(
        np.repeat(has[data["point_indexes"]][:, None], r * r, axis=1),
        axis=1,
        bitorder="little",
    )
    surfaced = recon.clone_with_changes(
        patch_height_codes_y_x=np.zeros((recon.point_count, r, r), dtype=np.int8),
        patch_visibility_y_x_bits=bits,
        patch_surface_status=np.zeros(recon.point_count, dtype=np.uint8),
    )
    out, report = refine_all_normals(
        surfaced, images, normal="masked_plane_normal", point_indexes=[2]
    )
    surface = report["points"][2]["outcome"]["by"]["surface"]
    assert surface["kind"] == "measured"
    assert report["measured_surfaces"] == 1
    status = np.asarray(out.patch_surface_status)
    assert status[2] == 1 and not status[unturned].any()
    codes = np.asarray(out.patch_height_codes_y_x)[2]
    assert (codes != -128).sum() == surface["included_texels"]
    path = tmp_path / "measured.sfmr"
    out.save(str(path), operation="test")
    valid, errors = verify_sfmr(str(path))
    assert valid, errors

    # The grown plane normal measures no surface, so it discards the one
    # point 2 holds and leaves the point unmeasured, with the default rows.
    flat, report = refine_all_normals(
        out, images, normal="grown_plane_normal", point_indexes=[2]
    )
    assert report["points"][2]["surface_discarded"] is True
    assert report["discarded_surfaces"] == 1
    assert not np.asarray(flat.patch_surface_status).any()
    assert not np.asarray(flat.patch_height_codes_y_x)[2].any()
    path = tmp_path / "flat.sfmr"
    flat.save(str(path), operation="test")
    valid, errors = verify_sfmr(str(path))
    assert valid, errors


def test_the_colour_reading_reaches_the_masked_plane_normal():
    """On seoul_bull v02 calibrated, every image of point 2 is calibrated:
    the masked-plane normal reads it by ZNCC by default and by colour with
    its setting ``colour_reading`` on, and the turned normal differs."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    calibrated, _ = recon.calibrate_colour_model(images)
    off, report_off = refine_all_normals(calibrated, images, point_indexes=[2])
    on, report_on = refine_all_normals(
        calibrated,
        images,
        point_indexes=[2],
        normal={"op": "masked_plane_normal", "params": {"colour_reading": True}},
    )
    assert report_off["points"][2]["outcome"]["by"]["read_by_colour"] is False
    assert report_on["points"][2]["outcome"]["by"]["read_by_colour"] is True
    assert not np.array_equal(np.asarray(off.normals)[2], np.asarray(on.normals)[2])


def _with_noise_over(images, recon, columns, point, covered):
    """The photographs ``images`` with noise painted over a part of the patch
    of ``point``, different in each view, so that the views agree on nothing
    there. ``covered`` takes the places the pixels' rays meet the patch's plane
    at, in half-extents from its centre along its two axes, and says which are
    painted. ``columns`` are the file's, from ``read_sfmr``."""
    centre = columns["positions_xyzw"][point, :3]
    u = columns["patch_u_halfvec_xyz"][point].astype(np.float64)
    v = columns["patch_v_halfvec_xyz"][point].astype(np.float64)
    normal = np.cross(u, v)
    images = list(images)
    for i in columns["image_indexes"][columns["point_indexes"] == point]:
        image = images[i].copy()
        height, width = image.shape[:2]
        rows, cols = np.mgrid[:height, :width]
        pixels = np.stack([cols.ravel() + 0.5, rows.ravel() + 0.5], axis=1)
        cam_from_world = RotQuaternion.from_wxyz_array(
            columns["quaternions_wxyz"][i]
        ).to_rotation_matrix()
        rays = recon.image_intrinsics(int(i)).pixel_to_ray_batch(pixels)
        rays = rays @ cam_from_world
        camera = -columns["translations_xyz"][i] @ cam_from_world
        depth = ((centre - camera) @ normal) / (rays @ normal)
        at = camera + rays * depth[:, None] - centre
        painted = covered(at @ u / (u @ u), at @ v / (v @ v)).reshape(height, width)
        # Squares of 4 px, larger than a texel of the patch in a photograph.
        noise = np.random.default_rng(int(i)).integers(
            0, 256, (height // 4 + 1, width // 4 + 1), dtype=np.uint8
        )
        noise = noise.repeat(4, axis=0).repeat(4, axis=1)[:height, :width]
        image[painted] = noise[painted, None]
        images[i] = image
    return images


def test_a_surface_beside_the_centre_is_not_measured_and_one_around_it_is():
    """On photographs with noise painted over a part of a point's patch, the
    largest piece the views agree on does not reach the point. With all but
    one side painted, whichever side, that piece lies beside the point: the
    point is not measured, and it keeps the normal the run gives it in a
    reconstruction that holds no patch surfaces. With a square about the point
    painted the piece lies all around it: it is the surface, with the centre
    texels as an island.

    The parts are painted, rather than found in the photographs, because where
    the views of a real point agree on only part of its patch, which texels
    they agree at changes with a grey level here and there, by which JPEG
    decoders differ from one processor architecture to another."""
    path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    recon = SfmrReconstruction.load(str(path))
    columns = read_sfmr(path)
    surfaces = recon.to_patch_surfaces()
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    # A point seen by four views, whose patch is about 66 px wide in them.
    point = 59

    def refine(value, covered):
        painted = _with_noise_over(images, recon, columns, point, covered)
        out, report = refine_all_normals(value, painted, point_indexes=[point])
        return out, report["points"][point]["outcome"]["by"]["surface"]

    beside = {
        "right": lambda s, t: s < 0.35,
        "left": lambda s, t: s > -0.35,
    }
    for side, covered in beside.items():
        out, measured = refine(surfaces, covered)
        assert measured == {"kind": "centre_not_surrounded"}, side
        assert not out.patch_surface_status[point], side
        flat, _ = refine(recon, covered)
        np.testing.assert_allclose(
            out.normals[point], flat.normals[point], rtol=0, atol=1e-6, err_msg=side
        )

    out, measured = refine(
        surfaces, lambda s, t: np.maximum(np.abs(s), np.abs(t)) < 0.4
    )
    assert out.patch_surface_status[point]
    included = np.asarray(out.patch_height_codes_y_x)[point] != -128
    assert measured == {"kind": "measured", "included_texels": included.sum()}
    assert included.sum() > 400
    # The centre texels, and around them a ring of which none is included.
    assert included[11:13, 11:13].all() and included[10:14, 10:14].sum() == 4


def _point_two():
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    return recon, images


def test_params_left_out_are_the_steps_own_defaults():
    """The id alone, the id with no settings and the settings written out give
    the same normal, and another value of the setting gives another."""
    recon, images = _point_two()

    def normal_of(normal):
        out, _ = refine_all_normals(recon, images, normal=normal, point_indexes=[2])
        return np.asarray(out.normals)[2]

    alone = normal_of("grown_plane_normal")
    full = {"op": "grown_plane_normal", "params": {"resolution": 24}}
    assert "\nresolution=24  " in ops.op_help("grown_plane_normal")
    for same in ({"op": "grown_plane_normal"}, full):
        np.testing.assert_array_equal(normal_of(same), alone)
    other = {"op": "grown_plane_normal", "params": {"resolution": 12}}
    assert not np.array_equal(normal_of(other), alone)


@pytest.mark.parametrize(
    "op, setting, given, plain, points",
    [
        ("grown_plane_normal", "resolution", np.int64(12), 12, None),
        (
            "masked_plane_normal",
            "read_half_extents",
            np.float64(2.0),
            2.0,
            [0, 3, 5, 7, 20],
        ),
    ],
    ids=["integer", "float"],
)
def test_a_numpy_value_is_taken_as_the_plain_one(
    sample, images, op, setting, given, plain, points
):
    """A numpy scalar in ``params`` gives the normals and the report the number
    it holds gives. Those are not the defaults' normals, so
    the setting was read; every point run is compared, since which points a
    step turns can depend on the platform's rounding."""

    def run(params):
        out, report = refine_all_normals(
            sample, images, normal={"op": op, "params": params}, point_indexes=points
        )
        return np.asarray(out.normals), report

    normals, report = run({setting: given})
    plain_normals, plain_report = run({setting: plain})
    np.testing.assert_array_equal(normals, plain_normals)
    assert report == plain_report
    defaults, _ = run({})
    assert not np.array_equal(normals, defaults)


_OPS_LISTED = '"grown_plane_normal" or "masked_plane_normal"'


def _nested_too_deep():
    value = []
    value.append(value)
    return value


@pytest.mark.parametrize(
    "normal, error, says",
    [
        *(
            (
                name,
                ValueError,
                f'`params.normal.op`: unknown op "{name}"; expected {_OPS_LISTED}',
            )
            for name in (
                "masked_plane",
                "grown_plane",
                "pairwise_flow_normal",
            )
        ),
        ({"params": {}}, ValueError, '`params.normal`: missing "op"'),
        (7, ValueError, "`params.normal`: expected an object"),
        (
            {"op": "grown_plane_normal", "params": {"weak_turn_deg": 20.0}},
            ValueError,
            "`params.normal.params.weak_turn_deg`: unknown key; the keys here are",
        ),
        (
            {"op": "masked_plane_normal", "params": {"grown_plane": {}}},
            ValueError,
            "`params.normal.params.grown_plane`: unknown key; the keys here are",
        ),
        (
            {"op": "grown_plane_normal", "params": {"resolution": 10**6}},
            ValueError,
            "`params.normal.params.resolution`: 1000000 is outside the range 2..=1024",
        ),
        (
            {"op": "grown_plane_normal", "params": {"resolution": "wide"}},
            ValueError,
            "`params.normal.params.resolution`: expected an integer",
        ),
        # A numpy array is read as the list it holds.
        (
            {"op": "grown_plane_normal", "params": {"resolution": np.array([24])}},
            ValueError,
            "`params.normal.params.resolution`: expected an integer, got a list",
        ),
        (
            {"op": "masked_plane_normal", "params": {"cell_side": 7}},
            ValueError,
            "the masked plane normal's cell_side",
        ),
        (
            {
                "op": "masked_plane_normal",
                "params": {"read_half_extents": float("nan")},
            },
            ValueError,
            "`params.normal.params.read_half_extents`",
        ),
        (
            {"op": "grown_plane_normal", "params": {"resolution": 2**70}},
            ValueError,
            "`params.normal.params.resolution`",
        ),
        ({"op": object()}, TypeError, "`params.normal.op` is a object"),
        ({1: 2}, TypeError, "`params.normal` has the key 1"),
        (
            {
                "op": "grown_plane_normal",
                "params": {"resolution": _nested_too_deep()},
            },
            ValueError,
            "levels deep",
        ),
    ],
)
def test_a_step_or_setting_it_does_not_take_is_refused_by_path(
    ground_truth, images, normal, error, says
):
    with pytest.raises(error) as raised:
        refine_all_normals(ground_truth, images, normal=normal)
    assert says in str(raised.value)


# The settings of each op, in the order its help lists them.
SETTINGS = {
    "masked_plane_normal": [
        "start",
        "read_half_extents",
        "cell_side",
        "colour_reading",
        "resolution",
    ],
    "grown_plane_normal": ["resolution"],
}


def _parsed(text):
    """The normal op and the settings ``text`` gives."""
    params = ops.parse_op_text(OP, text, setting="normal")
    assert set(params) == {"normal"}
    return params["normal"]


def test_the_text_form_reads_an_op_and_its_settings():
    """What the command line reads an op through; the text form
    itself is tested over every setting in Rust
    (``crates/sfmtool-ops/tests/normal_text_form.rs``)."""
    assert _parsed("")["op"] == NORMAL_OPS[0]
    read = _parsed("masked_plane_normal,cell_side=8,read_half_extents=2")
    # Only the settings the text gives, one at its default (8) among them.
    assert read == {
        "op": "masked_plane_normal",
        "params": {"cell_side": 8, "read_half_extents": 2.0},
    }
    # The step's own check of its settings runs too.
    with pytest.raises(ValueError, match="cell_side"):
        _parsed("cell_side=7")
    # A refusal names a key as the text writes it.
    with pytest.raises(ValueError, match="^`resolution`: 0 is outside"):
        _parsed("grown_plane_normal,resolution=0")
    with pytest.raises(ValueError, match="unknown op") as raised:
        _parsed("grown_plane")
    assert _OPS_LISTED in str(raised.value)

    for op in NORMAL_OPS:
        text = ops.op_help(op)
        assert text.startswith(f"{op}: ")
        # Every key it lists, at the default it lists, is read back.
        pairs = [
            line.split("  (")[0]
            for line in text.splitlines()
            if "=" in line.split("  (")[0]
            and not line.startswith(" ")
            and "with " not in line
        ]
        assert [pair.split("=")[0] for pair in pairs] == SETTINGS[op]
        assert _parsed(",".join([op, *pairs]))["op"] == op


def test_the_help_of_the_setting_says_what_each_op_is_good_for():
    """A paragraph for each op the setting takes, the default first, with what
    the op's own help calls good for."""
    paragraphs = ops.op_help(OP, "normal").split("\n\n")
    assert len(paragraphs) == len(NORMAL_OPS)
    for op, paragraph in zip(NORMAL_OPS, paragraphs):
        named, good_for = paragraph.split(": ", 1)
        assert named == op + (" (the default)" if op == NORMAL_OPS[0] else "")
        assert good_for
        assert f"\nGood for: {good_for}\n" in ops.op_help(op)


@pytest.mark.parametrize("setting", ["point_indexes", "size"])
def test_a_setting_whose_value_is_no_op_is_refused(setting):
    says = f'the op {OP} has no setting "{setting}" whose value is an op'
    for call in (
        lambda: ops.op_help(OP, setting),
        lambda: ops.parse_op_text(OP, "", setting=setting),
    ):
        with pytest.raises(ValueError) as raised:
            call()
        assert str(raised.value) == says
