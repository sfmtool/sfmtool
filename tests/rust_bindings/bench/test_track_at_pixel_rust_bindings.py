# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``bench.build_track_at_pixel`` and ``bench.TrackAtPixelSources``.

The capture is the 17-image seoul_bull fixture the other bench tests use, with
its own SIFT index and its clusters ``.matches``. A point is deleted from the
version and the query is made at one of its pixels, the way the evaluation
harness holds a point out.
"""

from pathlib import Path

import numpy as np
import pytest

from sfmtool import bench
from sfmtool.fileio import MatchesFile
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction

from ...conftest import cancel_as_called
from .test_bench_rust_bindings import (  # noqa: F401 (fixtures)
    sift_index,
    embedded,
    images,
    long_track_point,
)


@pytest.fixture(scope="module")
def sources(embedded, sift_index):  # noqa: F811
    forest, keypoints = sift_index
    matches = sorted(Path(embedded.workspace_dir).glob("matches/*.matches"))
    assert matches, "the fixture workspace holds a clusters .matches"
    return bench.TrackAtPixelSources(
        EditedReconstruction(embedded),
        forest,
        [keypoints[i] for i in range(len(embedded.image_names))],
        MatchesFile(str(matches[0])),
    )


def held_out(embedded, point):  # noqa: F811
    edited = EditedReconstruction(embedded)
    edited.delete_point(point)
    return edited


def test_a_held_out_point_is_rebuilt_on_its_pixel(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = held_out(embedded, long_track_point)

    track, report = bench.build_track_at_pixel(edited, images, sources, image, pixel)

    assert report["member"] in {"clusters", "transfer", "sweep", "constellation"}
    assert report["query_observation"] == 0
    assert isinstance(report["refusals"], list)
    assert track.stage == "track"
    query = track.observations[0]
    assert query["image"] == image
    assert query["verdict"] == "in"
    offset = np.linalg.norm(np.asarray(query["track"]["keypoint"]) - pixel)
    assert offset <= 2.0
    assert track.verdict_counts[0] >= 3
    assert report["final"]["in"] == track.verdict_counts[0]
    # Every in view was read by the localizer, and carries the score against
    # the bitmap that the final median gate and the bars judge.
    assert all(
        o["track"].get("seed_shift_px") is not None
        and o["track"].get("plain_zncc") is not None
        for o in track.observations
        if o["verdict"] == "in"
    )


def test_a_progress_records_one_phase_per_member_tried(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    progress = Progress()

    _, report = bench.build_track_at_pixel(
        held_out(embedded, long_track_point),
        images,
        sources,
        image,
        pixel,
        progress=progress,
    )

    # Each member refused, then the one that built the track, in the order
    # tried, each a phase at the top of the caller's progress.
    tried = [r["member"] for r in report["refusals"]] + [report["member"]]
    phases = progress.collected().phases()
    assert [p.name for p in phases if p.depth == 0] == tried


def test_a_cancelled_progress_stops_the_query(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    """A ``Progress`` cancelled before the call raises ``InterruptedError``
    and starts no phase."""
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        bench.build_track_at_pixel(
            held_out(embedded, long_track_point),
            images,
            sources,
            image,
            pixel,
            progress=progress,
        )
    assert progress.collected().phases() == []


def test_a_cancel_while_the_query_runs_raises_interrupted_error(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    """A cancel that lands while the query runs reaches it, which answers
    ``Cancelled``, raised as ``InterruptedError`` rather than a
    ``TrackAtPixelError``. A SIGINT pending as the call is entered runs a
    handler that cancels the ``Progress``. With no ``on_event`` the query runs
    on the calling thread and runs the handlers at its first event, the first
    member's phase opening, so the cancel lands while the query runs however
    fast it is."""
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = held_out(embedded, long_track_point)
    progress = Progress()
    ended = cancel_as_called(
        "build_track_at_pixel",
        progress,
        lambda: bench.build_track_at_pixel(
            edited, images, sources, image, pixel, progress=progress
        ),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
    assert len(progress.collected().phases()) >= 1


def test_a_refusal_carries_its_stage_reason_and_what_was_measured(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
):
    edited = EditedReconstruction(embedded)
    with pytest.raises(bench.TrackAtPixelError) as caught:
        bench.build_track_at_pixel(
            edited, images, sources, 0, (0.5, 0.5), members=["clusters"]
        )
    e = caught.value
    assert isinstance(e, ValueError)
    assert e.stage == "cascade"
    assert e.reason.startswith("every member refused; the last, clusters, at clusters")
    (refusal,) = e.diagnostics["refusals"]
    assert refusal["member"] == "clusters"
    assert refusal["stage"] == "clusters"
    assert refusal["diagnostics"]["clusters_near"] == 0


def test_a_query_off_the_photograph_is_refused_before_any_member_runs(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
):
    edited = EditedReconstruction(embedded)
    with pytest.raises(bench.TrackAtPixelError) as caught:
        bench.build_track_at_pixel(edited, images, sources, 0, (-5.0, 10.0))
    assert caught.value.stage == "query"
    assert caught.value.diagnostics == {}


def test_an_unknown_member_is_refused_by_name(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
):
    with pytest.raises(ValueError, match="unknown cascade member"):
        bench.build_track_at_pixel(
            EditedReconstruction(embedded),
            images,
            sources,
            0,
            (10.0, 10.0),
            members=["baseline"],
        )


def test_options_override_a_parameter_by_section_and_field(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    with pytest.raises(bench.TrackAtPixelError) as caught:
        bench.build_track_at_pixel(
            held_out(embedded, long_track_point),
            images,
            sources,
            image,
            pixel,
            options={"finish.min_in_views": 1000},
        )
    # The same query passes at the default bar (see the first test); with the
    # bar raised, the members that reach the gate refuse there, naming it.
    reasons = [r["reason"] for r in caught.value.diagnostics["refusals"]]
    assert any("(bar 1000)" in r for r in reasons)


def test_an_unknown_option_is_refused_by_name(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
):
    with pytest.raises(ValueError, match='unknown option "finish.no_such_field"'):
        bench.build_track_at_pixel(
            EditedReconstruction(embedded),
            images,
            sources,
            0,
            (10.0, 10.0),
            options={"finish.no_such_field": 1},
        )


def test_the_sources_need_one_keypoint_pair_per_image(
    embedded,  # noqa: F811
    sift_index,  # noqa: F811
):
    forest, keypoints = sift_index
    matches = sorted(Path(embedded.workspace_dir).glob("matches/*.matches"))
    with pytest.raises(ValueError, match="keypoints has 1 entries"):
        bench.TrackAtPixelSources(
            EditedReconstruction(embedded),
            forest,
            [keypoints[0]],
            MatchesFile(str(matches[0])),
        )


def test_threshold_options_set_the_bars_the_built_track_carries(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    # Each bar a little off its default, so the same query still passes.
    bars = {
        "min_zncc": 0.69,
        "min_zncc_middle": 0.49,
        "cluster_min_zncc": 0.69,
        "cluster_min_zncc_middle": 0.49,
        "max_shift_px": 3.1,
        "max_zncc_self_similarity_radius": 2.9,
        "max_projection_error_px": 39.0,
        "geometry_search_min_relative_zncc": 0.69,
        "geometry_search_min_relative_zncc_long_move": 0.83,
    }
    track, _ = bench.build_track_at_pixel(
        held_out(embedded, long_track_point),
        images,
        sources,
        image,
        pixel,
        options={f"thresholds.{k}": v for k, v in bars.items()},
    )
    assert track.thresholds == bars


def member_stages(edited, images, sources, image, pixel, member, options):  # noqa: F811
    """The stage records of one member's run, whether it built a track or
    refused."""
    try:
        _, report = bench.build_track_at_pixel(
            edited, images, sources, image, pixel, members=[member], options=options
        )
        return report
    except bench.TrackAtPixelError as e:
        (refusal,) = e.diagnostics["refusals"]
        return refusal["diagnostics"]


@pytest.mark.parametrize(
    ("member", "cheap", "half_widths"),
    [
        # The sweep's hypotheses each record their half-width; with no seed
        # view the member refuses without a fit.
        (
            "sweep",
            {"sweep.seed_views": 0},
            lambda d: [h["half_px"] for h in d["hypotheses"]],
        ),
        # The constellation's local prior records the seed's half-width; with
        # an unreachable inlier count the member refuses after the query.
        (
            "constellation",
            {"constellation.min_inliers": 10**6},
            lambda d: [d["radius_px"]],
        ),
    ],
)
def test_radius_options_bound_each_members_patch_half_width(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
    member,
    cheap,
    half_widths,
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = held_out(embedded, long_track_point)

    def widths(**options):
        d = member_stages(
            edited, images, sources, image, pixel, member, {**cheap, **options}
        )
        found = half_widths(d)
        assert found
        return found

    # A floor above every neighbour's half-width lifts them all to it, and a
    # ceiling under the default floor holds them all at it.
    assert set(widths(**{f"{member}.min_radius_px": 39.0})) == {39.0}
    assert set(widths(**{f"{member}.max_radius_px": 2.5})) == {2.5}


def test_transfer_radius_options_change_the_size_its_candidates_are_fitted_at(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    """The transfer member records no half-width, so its bounds are seen in
    the score of the depth modes it fitted, which a patch of another size
    changes."""
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = held_out(embedded, long_track_point)

    # The candidates are scored before the finish, so the finish's steps are
    # turned off, and each candidate is fitted with no anchored refit; the
    # patch size changes the scores either way.
    cheap = {
        "finish.normal_prior": False,
        "finish.geometry_search": False,
        "finish.clean": False,
        "finish.anchor_refits": 0,
    }

    def scores(**options):
        d = member_stages(
            edited, images, sources, image, pixel, "transfer", {**cheap, **options}
        )
        found = [c["score"] for c in d["tried"]]
        assert found
        return found

    default = scores()
    assert scores(**{"transfer.min_radius_px": 39.0}) != default
    assert scores(**{"transfer.max_radius_px": 2.5}) != default


def test_the_constellation_depth_mode_gap_splits_its_prior_into_modes(
    embedded,  # noqa: F811
    images,  # noqa: F811
    sources,
    long_track_point,  # noqa: F811
):
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = held_out(embedded, long_track_point)

    def mode_counts(**options):
        # An unreachable inlier count refuses the member after its prior.
        options = {"constellation.min_inliers": 10**6, **options}
        d = member_stages(
            edited, images, sources, image, pixel, "constellation", options
        )
        return [m["count"] for m in d["prior"]["depth_modes"]]

    # The default gap keeps neighbours on one surface together; a gap of 1
    # splits between any two depths, so every mode holds one neighbour.
    assert max(mode_counts()) > 1
    split = mode_counts(**{"constellation.depth_mode_gap": 1.0})
    assert len(split) > 1 and set(split) == {1}
