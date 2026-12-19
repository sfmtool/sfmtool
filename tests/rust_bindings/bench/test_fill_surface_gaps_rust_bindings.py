# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.bench.fill_surface_gaps``: a patch measured from the
photographs between each pair of neighbouring measured patches that look like
one surface, added to a new reconstruction, with a report.

They run on the seoul_bull ground truth and its photographs, read in place
and never written. The binding is what is tested here, so the patches are
given their surfaces in the cheapest way that makes them neighbours of a
site: the ground truth is put in patch surfaces and every finite point's flat
square is marked measured, which reads no photograph. The site rule and the
measurement are tested in Rust, in ``bench/tests/fill_surface_gaps.rs``.
"""

import numpy as np
import pytest

from sfmtool.bench import fill_surface_gaps
from sfmtool.fileio import read_image_rgb
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

REFUSALS = {
    "dissimilar_size",
    "too_close",
    "too_few_shared_images",
    "too_few_edge_texels",
    "depth_edge",
    "crease",
    "covered",
    "next_to_site",
}
DROPS = {
    "step",
    "no_finite_position",
    "not_converged",
    "too_few_views",
    "not_localizable",
    "mask_too_small",
    "moved_off_site",
}


@pytest.fixture(scope="module")
def ground_truth():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


@pytest.fixture(scope="module")
def images(ground_truth):
    """The ground truth's photographs, one per image."""
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in ground_truth.image_names]


@pytest.fixture(scope="module")
def surfaced(ground_truth):
    """The ground truth in patch surfaces, with the flat square of every
    finite point that has a patch marked measured."""
    return _surfaced(ground_truth)


def _surfaced(ground_truth):
    """`ground_truth` in patch surfaces, with the flat square of every
    finite point that has a patch marked measured."""
    recon = ground_truth.to_patch_surfaces()
    status = np.asarray(recon.patch_surface_status).copy()
    codes = np.asarray(recon.patch_height_codes_y_x)
    has_patch = (codes != -128).any(axis=(1, 2))
    status[has_patch & ~np.asarray(recon.point_is_at_infinity)] = 1
    return recon.clone_with_changes(
        patch_height_codes_y_x=codes.copy(),
        patch_visibility_y_x_bits=np.asarray(recon.patch_visibility_y_x_bits).copy(),
        patch_surface_status=status,
    )


@pytest.fixture(scope="module")
def filled(surfaced, images):
    return fill_surface_gaps(surfaced, images)


def _assert_counts_add_up(report):
    assert set(report["refusals"]) == REFUSALS
    assert set(report["drops"]) == DROPS
    sites = report["sites"]
    assert report["candidate_pairs"] == sum(report["refusals"].values()) + len(sites)
    # The fixture's colour model calibrates no image.
    assert report["colour_test"] == "not_available"
    assert report["accepted"] + report["dropped"] == len(sites)
    outcomes = [s["outcome"] for s in sites]
    assert report["accepted"] == outcomes.count("accepted")
    for name, count in report["drops"].items():
        assert count == outcomes.count(name), name
    assert sum(report["drops"].values()) == report["dropped"]


def test_fill_ins_are_added_after_the_points_and_reported(surfaced, filled):
    out, report = filled
    assert isinstance(out, SfmrReconstruction)
    _assert_counts_add_up(report)
    assert report["points_at_infinity"] == surfaced.infinity_point_count
    assert report["accepted"] >= 1, report["drops"]
    n = surfaced.point_count
    assert out.point_count == n + report["accepted"]
    # The value's own points are as they were, and the value handed in is
    # not changed.
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw)[:n], np.asarray(surfaced.positions_xyzw)
    )
    np.testing.assert_array_equal(
        np.asarray(out.patch_surface_status)[:n],
        np.asarray(surfaced.patch_surface_status),
    )

    accepted = [s for s in report["sites"] if s["outcome"] == "accepted"]
    assert [s["point"] for s in accepted] == list(range(n, out.point_count))
    gaps = [s["gap_px"] for s in report["sites"]]
    assert gaps == sorted(gaps)
    positions = np.asarray(out.positions_xyzw)
    for site in accepted:
        a, b = site["neighbours"]
        assert 0 <= a < b < n
        p = site["point"]
        assert positions[p, 3] == 1.0
        assert out.patch_surface_status[p] == 1
        assert site["views"] >= 2
        assert 0.5 <= site["included_share"] <= 1.0
        # In the gap it was placed in: within its half-extent across the
        # site's normal and two along it.
        offset = np.linalg.norm(positions[p, :3] - np.asarray(site["centre"]))
        assert offset < np.sqrt(5.0) * site["half_extent"]
        assert offset / site["half_extent"] == pytest.approx(
            site["moved_half_extents"], abs=1e-3
        )
        assert len(site["agreement"]) == 2
        z = [abs(side["z"]) for side in site["agreement"] if side is not None]
        for side in site["agreement"]:
            if side is not None:
                assert set(side) == {"parallax_px", "z", "texels"}
                assert side["texels"] >= 8
        assert site["worst_abs_z"] == (max(z) if z else None)
    for site in report["sites"]:
        if site["outcome"] != "accepted":
            assert site["outcome"] in DROPS
            assert site["reason"]


def test_a_second_run_fills_no_site_of_the_first(filled, images):
    out, report = filled
    again, second = fill_surface_gaps(out, images)
    _assert_counts_add_up(second)
    first_sites = {
        tuple(s["neighbours"]) for s in report["sites"] if s["outcome"] == "accepted"
    }
    assert first_sites.isdisjoint(tuple(s["neighbours"]) for s in second["sites"])
    assert second["refusals"]["covered"] >= len(first_sites)


def test_the_keywords_reach_the_run(surfaced, images, filled):
    """A keypoint noise a thousandth of the default leaves no site and
    refuses more pairs as depth edges, and a separation range of a fiftieth
    of a half-extent examines fewer pairs and fills nothing."""
    _, default = filled
    out, report = fill_surface_gaps(surfaced, images, keypoint_sigma_px=1e-4)
    _assert_counts_add_up(report)
    assert report["candidate_pairs"] == default["candidate_pairs"]
    assert report["sites"] == []
    assert report["refusals"]["depth_edge"] > default["refusals"]["depth_edge"]
    assert out.point_count == surfaced.point_count

    _, report = fill_surface_gaps(
        surfaced, images, min_separation=0.01, max_separation=0.02
    )
    assert report["candidate_pairs"] < default["candidate_pairs"]
    assert report["accepted"] == 0


def test_the_colour_reading_reaches_the_masked_plane_normal(ground_truth, images):
    """Over the ground truth calibrated, the fill-ins are measured by the
    masked-plane normal read by ZNCC by default, and by colour with
    ``colour_reading=True``, which measures other fill-ins."""
    calibrated, _ = ground_truth.calibrate_colour_model(images)
    calibrated = _surfaced(calibrated)
    # The pairs within two half-extents, about half of them, are enough.
    off, by_zncc = fill_surface_gaps(calibrated, images, max_separation=2.0)
    on, by_colour = fill_surface_gaps(
        calibrated, images, max_separation=2.0, colour_reading=True
    )
    assert by_zncc["colour_test"] == by_colour["colour_test"] == "applied"
    assert by_zncc["candidate_pairs"] == by_colour["candidate_pairs"]
    assert by_zncc["sites"] != by_colour["sites"]
    first = ground_truth.point_count
    assert not np.array_equal(
        np.asarray(off.normals)[first : first + 3],
        np.asarray(on.normals)[first : first + 3],
    )


def test_the_progress_receives_the_stages_and_can_stop_the_run(surfaced, images):
    events = []
    progress = Progress(on_event=events.append)
    _, report = fill_surface_gaps(
        surfaced, images, keypoint_sigma_px=1e-4, progress=progress
    )
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["find sites", "measure fill-ins", "write back"]
    pairs = [e for e in events if isinstance(e, Event.Count) and e.unit == "pairs"]
    assert pairs[-1].done == pairs[-1].total == report["candidate_pairs"]
    [message] = [e for e in events if isinstance(e, Event.Message)]
    assert message.level == "info"
    assert message.text.startswith("0 fill-ins written at 0 sites of ")

    stopped = Progress()
    stopped.cancel()
    with pytest.raises(InterruptedError):
        fill_surface_gaps(surfaced, images, progress=stopped)


def test_a_value_or_a_keyword_the_run_does_not_take_is_refused(
    ground_truth, surfaced, images
):
    with pytest.raises(ValueError, match="holds no patch surface"):
        fill_surface_gaps(ground_truth, images)
    with pytest.raises(ValueError, match="max_fits is 0"):
        fill_surface_gaps(surfaced, images, max_fits=0)
    with pytest.raises(ValueError, match="max_separation is 1"):
        fill_surface_gaps(surfaced, images, max_separation=1.0)
    with pytest.raises(ValueError, match="keypoint_sigma_px"):
        fill_surface_gaps(surfaced, images, keypoint_sigma_px=float("nan"))
    with pytest.raises(ValueError):
        fill_surface_gaps(surfaced, images[:3])
