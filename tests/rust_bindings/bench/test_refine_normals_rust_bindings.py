# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.bench.refine_normals``: every finite point of a
reconstruction, or the points of a list, turned to its masked-plane normal,
the default, or its grown-plane or pairwise-flow normal, and written back as
one new value. Most of the tests run the grown-plane normal, the cheapest.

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

from sfmtool.bench import (
    NORMAL_OPS,
    normal_op_help,
    parse_normal_text,
    refine_normals,
)
from sfmtool.fileio import read_image_rgb, read_sfmr, verify_sfmr
from sfmtool.patches import ImagePyramidSet
from sfmtool.photographs import PhotographCache
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    SEOUL_BULL_POINT_STEP,
    every_nth_point,
    points_with_a_patch_surface,
)
from tests.rust_bindings.bench.test_bench_normal_rust_bindings import (
    PAIRWISE_DEFAULTS,
)

OUTCOMES = {
    "turned",
    "none_joined",
    "weak_turn",
    "not_refined",
    "no_bitmap",
    "at_infinity",
    "not_asked",
}


def _load():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


def _sample():
    """Every eighth point of the ground truth (``SEOUL_BULL_POINT_STEP``): 35
    points, 88, 96 and 192 of them at infinity. A run over every one of them
    costs about an eighth of one over all 280, and meets the outcomes turned,
    low-confidence, no view joined (point 40, whose views' whole-grid scores
    are at most 0.27 against the floor of 0.5) and at infinity. A weak turn
    is decided too close to its bars to read off the default run on every
    platform, so :func:`test_a_large_turn_on_weak_evidence_keeps_its_normal`
    makes one."""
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
    return refine_normals(sample, images, normal="grown_plane_normal")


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
        if p["outcome"] == "turned" and not p["unchanged"]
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
    outcomes = [p["outcome"] for p in points]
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

    turned = [p for p in points if p["outcome"] == "turned"]
    assert report["unchanged"] == sum(p["unchanged"] for p in turned)
    assert report["low_confidence"] == sum(p["low_confidence"] for p in turned)
    assert all(p["joined"] >= 1 for p in turned)
    assert report["median_turn_deg"] == pytest.approx(
        np.median([p["turn_deg"] for p in turned])
    )
    for p in points:
        if p["outcome"] == "weak_turn":
            assert p["turn_deg"] >= 0.0
        if p["outcome"] == "not_refined":
            assert p["error"] and p["reason"]


def test_a_turned_points_agreement_is_a_finite_score(refined):
    _, report = refined
    agreements = [p["agreement"] for p in report["points"] if p["outcome"] == "turned"]
    assert agreements
    assert all(np.isfinite(a) and -1.0 <= a <= 1.0 for a in agreements)
    assert report["mean_agreement"] == pytest.approx(np.mean(agreements))


# Row 8 of the sample, point 64 of the ground truth, whose grown-plane normal
# turns about 56 degrees. With a weak-turn bar of 10 degrees and a ratio to
# sigma that no sigma reaches, the weak-turn rule judges that turn alone, 46
# degrees over the bar, so the outcome does not hang on the last bits of the
# turn or the sigma.
_WEAK_TURN_ROW = 8
_WEAK_TURN_OPTIONS = {"weak_turn_deg": 10.0, "min_turn_sigma_ratio": 1e9}


def test_a_large_turn_on_weak_evidence_keeps_its_normal(sample, images):
    out, report = refine_normals(
        sample,
        images,
        normal={"op": "grown_plane_normal", "params": _WEAK_TURN_OPTIONS},
        point_indexes=[_WEAK_TURN_ROW],
    )
    status = report["points"][_WEAK_TURN_ROW]
    assert set(status) == {
        "index",
        "outcome",
        "surface_discarded",
        "turn_deg",
        "agreement",
    }
    assert status["outcome"] == "weak_turn"
    assert status["turn_deg"] >= _WEAK_TURN_OPTIONS["weak_turn_deg"]
    assert report["read"] == report["weak_turn"] == 1
    assert report["turned"] == report["none_joined"] == report["kept"] == 0
    # The point is left as it was, and so is every point not asked for.
    np.testing.assert_array_equal(np.asarray(out.normals), np.asarray(sample.normals))


def test_a_list_of_points_refines_those_and_leaves_the_rest(sample, images, refined):
    _, full = refined
    finite = np.flatnonzero(~np.asarray(sample.point_is_at_infinity))
    at_infinity = int(np.flatnonzero(np.asarray(sample.point_is_at_infinity))[0])
    listed = [int(finite[3]), int(finite[10]), at_infinity, int(finite[3])]

    out, report = refine_normals(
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
            assert p["outcome"] == "not_asked"
    before = np.asarray(sample.normals)
    after = np.asarray(out.normals)
    unlisted = np.ones(sample.point_count, dtype=bool)
    unlisted[list(asked)] = False
    np.testing.assert_array_equal(after[unlisted], before[unlisted])
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(sample.positions_xyzw)
    )

    # An empty list refines nothing.
    _, none = refine_normals(sample, images, point_indexes=[])
    assert none["read"] == 0
    assert none["not_asked"] == sample.point_count


def test_a_run_it_cannot_do_is_refused(ground_truth, images):
    with pytest.raises(ValueError, match="was asked for"):
        refine_normals(ground_truth, images, point_indexes=[ground_truth.point_count])
    with pytest.raises(ValueError, match="images must be parallel"):
        refine_normals(ground_truth, images[:-1])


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

    out, report = refine_normals(one, images, point_indexes=[0])
    status = report["points"][0]
    assert status["outcome"] == "not_refined"
    assert status["error"] == "too_few_observations"
    assert status["reason"]
    assert report["kept"] == 1
    np.testing.assert_array_equal(
        np.asarray(out.normals)[0], np.asarray(one.normals)[0]
    )


def test_the_progress_receives_the_stages_and_the_points_in_order(ground_truth, images):
    """The run reports its two stages, a count of points that climbs in
    order to the points refined, each listed point counted once, and its
    totals as an info message; the events reach ``on_event`` on the calling
    thread."""
    finite = np.flatnonzero(~np.asarray(ground_truth.point_is_at_infinity))
    events = []
    progress = Progress(on_event=events.append)
    _, report = refine_normals(
        ground_truth,
        images,
        normal="grown_plane_normal",
        point_indexes=finite[:20].tolist() * 2,
        progress=progress,
    )
    counts = [e for e in events if isinstance(e, Event.Count)]
    assert [(c.total, c.unit) for c in counts] == [(20, "points")] * len(counts)
    done = [c.done for c in counts]
    assert done == sorted(set(done)), done
    assert done[-1] == report["read"] == 20
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["refine normals", "write back"]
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
    out, _ = refine_normals(surfaced, pyramids, point_indexes=points, progress=progress)
    phases = progress.collected().phases()
    top = [p.name for p in phases if p.depth == 0]
    assert top == [
        "refine normals",
        "write back",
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
    same, _ = refine_normals(surfaced, pyramids, point_indexes=points, progress=plain)
    assert [p.name for p in plain.collected().phases()] == [
        "refine normals",
        "write back",
    ]

    def saved_hash(recon, name):
        recon.save(str(tmp_path / name), operation="test")
        return SfmrReconstruction.load(str(tmp_path / name)).content_xxh128

    assert saved_hash(same, "plain.sfmr") == saved_hash(out, "detailed.sfmr") != ""


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


@pytest.mark.parametrize("given", [True, False], ids=["progress", "no_progress"])
def test_a_signal_stops_the_run_and_its_handlers_exception_is_raised(
    ground_truth, images, given
):
    """A SIGINT raised from another thread a moment into a pairwise-flow run
    over every point, which takes about a minute, stops it, with a
    ``Progress`` or without one: the binding runs Python's signal handlers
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
            refine_normals(
                ground_truth, images, normal="pairwise_flow_normal", progress=progress
            )
        elapsed = time.perf_counter() - started
    finally:
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)
    # Stopped within a part of one point's step per worker, long before the
    # whole run's minute, and before every point was refined.
    assert elapsed < 10.0
    if progress is not None:
        assert progress.is_cancelled
        count = progress.collected().count()
        assert count is None or count.done < ground_truth.point_count


def test_the_pairwise_flow_normal_runs_that_step_and_reports_its_outcomes():
    """On seoul_bull v02 the pairwise-flow normal turns point 2, whose normal
    every round reads about 41 degrees from its mean viewing direction, and
    with the bar on that direction lowered to 20 degrees leaves it unstable."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]

    out, report = refine_normals(
        recon, images, normal="pairwise_flow_normal", point_indexes=[2]
    )
    turned = report["points"][2]
    assert set(turned) == {
        "index",
        "outcome",
        "surface_discarded",
        "turn_deg",
        "unchanged",
        "single_pair",
        "chosen_radius",
        "sigma_deg",
    }
    assert turned["outcome"] == "turned"
    assert not turned["single_pair"] and not turned["unchanged"]
    assert turned["chosen_radius"] in PAIRWISE_DEFAULTS["radii"]
    assert 0.0 < turned["sigma_deg"] <= PAIRWISE_DEFAULTS["max_sigma_deg"]
    assert turned["turn_deg"] > 0.0
    assert report["read"] == 1
    assert report["turned"] == 1 and report["unstable"] == 0
    assert report["undetermined"] == report["single_pair"] == 0
    assert report["none_joined"] == report["weak_turn"] == 0
    assert report["low_confidence"] == 0
    assert report["mean_agreement"] is None
    before = np.asarray(recon.normals)
    after = np.asarray(out.normals)
    assert not np.allclose(after[2], before[2])
    unturned = np.ones(recon.point_count, dtype=bool)
    unturned[2] = False
    np.testing.assert_array_equal(after[unturned], before[unturned])

    # The same point with the bar on the mean viewing direction at 20 degrees,
    # half its normal's angle from that direction, is unstable and keeps its
    # normal.
    out, report = refine_normals(
        recon,
        images,
        normal={
            "op": "pairwise_flow_normal",
            "params": {"max_normal_from_mean_view_deg": 20.0},
        },
        point_indexes=[2],
    )
    assert report["points"][2] == {
        "index": 2,
        "outcome": "unstable",
        "surface_discarded": False,
    }
    assert report["read"] == 1
    assert report["unstable"] == 1 and report["turned"] == 0
    np.testing.assert_array_equal(np.asarray(out.normals), before)

    # A flow setting reaches the step: a flow patch wider than every crop
    # leaves every pair with no flow, so the normal is undetermined.
    _, report = refine_normals(
        recon,
        images,
        normal={
            "op": "pairwise_flow_normal",
            "params": {"rounds": 1, "flow": {"patch_size": 4096}},
        },
        point_indexes=[2],
    )
    assert report["points"][2] == {
        "index": 2,
        "outcome": "undetermined",
        "surface_discarded": False,
    }
    assert report["undetermined"] == 1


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

    out, report = refine_normals(recon, images, point_indexes=[2])
    turned = report["points"][2]
    assert set(turned) == {
        "index",
        "outcome",
        "surface_discarded",
        "turn_deg",
        "unchanged",
        "grown_plane_turned",
        "masked_outcome",
        "masked_rounds",
        "member_cells",
        "sigma_deg",
        "read_by_colour",
    }
    assert turned["outcome"] == "turned"
    # The colour model calibrates no image, and the colour reading is off.
    assert turned["read_by_colour"] is False
    assert report["measured_surfaces"] == 0
    assert turned["masked_outcome"] in {
        "converged",
        "converged_reversal",
        "converged_read_back",
        "max_rounds",
        "too_few_cells",
        "no_reference",
    }
    assert turned["member_cells"] > 0 and turned["sigma_deg"] > 0.0
    assert turned["masked_rounds"] > 0
    assert turned["turn_deg"] > 0.0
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
    out, report = refine_normals(
        surfaced, images, normal="masked_plane_normal", point_indexes=[2]
    )
    turned = report["points"][2]
    assert turned["surface"] == "measured"
    assert report["measured_surfaces"] == 1
    status = np.asarray(out.patch_surface_status)
    assert status[2] == 1 and not status[unturned].any()
    codes = np.asarray(out.patch_height_codes_y_x)[2]
    assert (codes != -128).sum() == turned["included_texels"]
    path = tmp_path / "measured.sfmr"
    out.save(str(path), operation="test")
    valid, errors = verify_sfmr(str(path))
    assert valid, errors

    # The grown plane normal measures no surface, so it discards the one
    # point 2 holds and leaves the point unmeasured, with the default rows.
    flat, report = refine_normals(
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
    off, report_off = refine_normals(calibrated, images, point_indexes=[2])
    on, report_on = refine_normals(
        calibrated,
        images,
        point_indexes=[2],
        normal={"op": "masked_plane_normal", "params": {"colour_reading": True}},
    )
    assert report_off["points"][2]["read_by_colour"] is False
    assert report_on["points"][2]["read_by_colour"] is True
    assert not np.array_equal(np.asarray(off.normals)[2], np.asarray(on.normals)[2])


def test_the_ops_are_listed_the_default_first():
    assert NORMAL_OPS == (
        "masked_plane_normal",
        "grown_plane_normal",
        "pairwise_flow_normal",
        "grid_plane_normal",
        "finite_difference_normal",
    )


def _point_two():
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    return recon, images


def test_the_grid_plane_and_finite_difference_normals_run():
    """The two steps the binding took by no method name turn points, and the
    report has the step's own figures for each. Which points the grid plane
    turns depends on the last bits of the renders, so the test runs over all of
    them: under noise of one level it turned 17 to 22 of the 274."""
    recon, images = _point_two()
    common = {"index", "outcome", "surface_discarded", "turn_deg", "unchanged"}
    for normal, own in [
        (
            {"op": "grid_plane_normal", "params": {"max_iterations": np.int64(3)}},
            {"iterations", "score_after", "normal_precision_deg"},
        ),
        ("finite_difference_normal", {"both_axes", "off_plane"}),
    ]:
        out, report = refine_normals(recon, images, normal=normal)
        turned = [p for p in report["points"] if p and p["outcome"] == "turned"]
        assert report["turned"] == len(turned) > 0
        before, after = np.asarray(recon.normals), np.asarray(out.normals)
        for status in turned:
            assert set(status) == common | own
            assert not np.array_equal(after[status["index"]], before[status["index"]])
            if "iterations" in own:
                assert status["iterations"] <= 3


def test_params_left_out_are_the_steps_own_defaults():
    """The id alone, the id with no settings and the settings written out give
    the same normal, and a nested setting gives another."""
    recon, images = _point_two()

    def normal_of(normal):
        out, _ = refine_normals(recon, images, normal=normal, point_indexes=[2])
        return np.asarray(out.normals)[2]

    alone = normal_of("grown_plane_normal")
    full = {
        "op": "grown_plane_normal",
        "params": {"fit": {"localize": {"resolution": 24}}, "weak_turn_deg": 70.0},
    }
    help_text = normal_op_help("grown_plane_normal")
    assert "\nfit.localize.resolution=24  " in help_text
    assert "\nweak_turn_deg=70" in help_text
    for same in ({"op": "grown_plane_normal"}, full):
        np.testing.assert_array_equal(normal_of(same), alone)
    side = {"resolution": 12}
    fit = {"localize": side, "refine": side, "evaluate": {"localize": side}}
    nested = normal_of({"op": "grown_plane_normal", "params": {"fit": fit}})
    assert not np.array_equal(nested, alone)


_OPS_LISTED = (
    '"grown_plane_normal", "pairwise_flow_normal", "masked_plane_normal", '
    '"grid_plane_normal" or "finite_difference_normal"'
)


def _nested_too_deep():
    value = []
    value.append(value)
    return value


@pytest.mark.parametrize(
    "normal, error, says",
    [
        *(
            (
                old,
                ValueError,
                f'`normal.op`: unknown op "{old}"; expected {_OPS_LISTED}',
            )
            for old in (
                "masked_plane",
                "grown_plane",
                "pairwise_flow",
                "finite_difference",
            )
        ),
        ({"params": {}}, ValueError, '`normal`: missing "op"'),
        (7, ValueError, "`normal`: expected an object"),
        (
            {"op": "grown_plane_normal", "params": {"rounds": 1}},
            ValueError,
            "`normal.params.rounds`: unknown key; the keys here are",
        ),
        (
            {
                "op": "masked_plane_normal",
                "params": {"grown_plane": {"spot_window": 0}},
            },
            ValueError,
            "`normal.params.grown_plane.spot_window`",
        ),
        (
            {
                "op": "masked_plane_normal",
                "params": {"start": "given", "grown_plane": {"spot_window": 7}},
            },
            ValueError,
            '`normal.params.grown_plane`: not read: `start` is "given"',
        ),
        (
            {
                "op": "finite_difference_normal",
                "params": {"fit": {"evaluate": {"localize": {"resolution": 10**6}}}},
            },
            ValueError,
            "`normal.params.fit.evaluate.localize.resolution`: 1000000 is outside the "
            "range 2..=1024",
        ),
        (
            {
                "op": "grown_plane_normal",
                "params": {"fit": {"localize": {"resolution": "wide"}}},
            },
            ValueError,
            "`normal.params.fit.localize.resolution`: expected an integer",
        ),
        (
            {"op": "grown_plane_normal", "params": {"working_resolution": 2**31}},
            ValueError,
            "working_resolution",
        ),
        (
            {"op": "pairwise_flow_normal", "params": {"max_pairs": 1}},
            ValueError,
            "max_pairs",
        ),
        (
            {"op": "pairwise_flow_normal", "params": {"flow": {"patch_size": 0}}},
            ValueError,
            "patch_size",
        ),
        (
            {"op": "grown_plane_normal", "params": {"weak_turn_deg": float("nan")}},
            ValueError,
            "the grown plane normal's weak_turn_deg",
        ),
        (
            {"op": "grown_plane_normal", "params": {"weak_turn_deg": 2**70}},
            ValueError,
            "`normal.params.weak_turn_deg`",
        ),
        ({"op": object()}, TypeError, "`normal.op` is a object"),
        ({1: 2}, TypeError, "`normal` has the key 1"),
        (
            {"op": "pairwise_flow_normal", "params": {"radii": _nested_too_deep()}},
            ValueError,
            "levels deep",
        ),
    ],
)
def test_a_step_or_setting_it_does_not_take_is_refused_by_path(
    ground_truth, images, normal, error, says
):
    with pytest.raises(error) as raised:
        refine_normals(ground_truth, images, normal=normal)
    assert says in str(raised.value)


@pytest.mark.parametrize("keyword", ["method", "resolution", "colour_reading"])
def test_the_step_keywords_are_gone(ground_truth, images, keyword):
    with pytest.raises(TypeError, match=keyword):
        refine_normals(ground_truth, images, **{keyword: None})


def test_the_text_form_reads_an_op_and_its_settings():
    """The two helpers the command line reads an op through; the text form
    itself is tested over every setting in Rust
    (``crates/sfmtool-ops/tests/normal_text_form.rs``)."""
    assert parse_normal_text("")["op"] == NORMAL_OPS[0]
    read = parse_normal_text(
        "grown_plane_normal,window_fractions=[0.5,1],spot_window=9"
    )
    # Only the settings the text gives, one at its default (9) among them.
    assert read == {
        "op": "grown_plane_normal",
        "params": {"window_fractions": [0.5, 1.0], "spot_window": 9},
    }
    # A group written as JSON gives the settings it holds and no other.
    for text, params in [
        ("grown_plane={}", {"grown_plane": {}}),
        ("start=given,grown_plane={}", {"start": "given", "grown_plane": {}}),
        (
            'fit={"localize":{"resolution":32}}',
            {"fit": {"localize": {"resolution": 32}}},
        ),
    ]:
        assert parse_normal_text(text) == {"op": NORMAL_OPS[0], "params": params}
    # A setting the step would leave unread is refused at its key.
    with pytest.raises(ValueError, match="^`grown_plane`: not read"):
        parse_normal_text("start=given,grown_plane.spot_window=9")
    # The step's own check of its settings together runs too.
    with pytest.raises(ValueError, match="first_rung_min_deg"):
        parse_normal_text(
            "grown_plane_normal,first_rung_min_deg=30,first_rung_max_deg=20"
        )

    for op in NORMAL_OPS:
        text = normal_op_help(op)
        assert text.startswith(f"{op}: ")
        # Every key it lists, at the default it lists, is read back.
        pairs = [
            line.split("  (")[0]
            for line in text.splitlines()
            if "=" in line.split("  (")[0]
            and not line.startswith(" ")
            and "with " not in line
        ]
        # The keys of a group that is off by default are listed too.
        off = tuple(pair[: -len("=none")] + "." for pair in pairs if "=none" in pair)
        pairs = [pair for pair in pairs if not pair.startswith(off)]
        assert len(pairs) > 40
        assert parse_normal_text(",".join([op, *pairs]))["op"] == op
    # With no op, a paragraph for each one, what its own help calls good for.
    paragraphs = normal_op_help().split("\n\n")
    assert len(paragraphs) == len(NORMAL_OPS)
    for op, paragraph in zip(NORMAL_OPS, paragraphs):
        named, good_for = paragraph.split(": ", 1)
        assert named == op + (" (the default)" if op == NORMAL_OPS[0] else "")
        assert good_for
        assert f"\nGood for: {good_for}\n" in normal_op_help(op)
    with pytest.raises(ValueError, match="unknown op") as raised:
        normal_op_help("grown_plane")
    assert _OPS_LISTED in str(raised.value)
