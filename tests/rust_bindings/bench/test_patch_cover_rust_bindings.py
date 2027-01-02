# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.bench.build_patch_cover``: a new reconstruction whose
points are a few large patches that cover the photographs, with a report.

They run on a few points of the seoul_bull ground truth and its photographs,
read in place and never written. The binding is what is tested here; the
growing of a patch and what is kept of it are tested in Rust, in
``bench/tests/patch_cover.rs``.
"""

import shutil

import numpy as np
import pytest

from sfmtool.bench import build_patch_cover
from sfmtool.fileio import read_image_rgb
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def ground_truth():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


@pytest.fixture(scope="module")
def images(ground_truth):
    """The ground truth's photographs, one per image."""
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in ground_truth.image_names]


@pytest.fixture(scope="module")
def few(ground_truth):
    """The ground truth's finite points that the most images observe."""
    counts = np.bincount(
        np.asarray(ground_truth.track_point_indexes),
        minlength=ground_truth.point_count,
    )
    counts[np.asarray(ground_truth.positions_xyzw)[:, 3] == 0] = 0
    mask = np.zeros(ground_truth.point_count, bool)
    mask[np.argsort(-counts, kind="stable")[:6]] = True
    return ground_truth.filter_points_by_mask(mask)


@pytest.fixture(scope="module")
def covered(few, images):
    """The cover of the few points, its report and the events of the run."""
    events = []
    cover, report = build_patch_cover(
        few, images, progress=Progress(on_event=events.append)
    )
    return cover, report, events


def test_the_cover_holds_the_patches_the_report_names(few, covered, tmp_path):
    cover, report, _ = covered
    assert cover.image_names == few.image_names
    np.testing.assert_array_equal(cover.quaternions_wxyz, few.quaternions_wxyz)
    kept = [s for s in report["starts"] if s["outcome"] == "kept"]
    assert report["patches"] == cover.point_count == len(kept) > 0
    assert [s["point"] for s in kept] == list(range(len(kept)))
    assert report["candidates"] == few.point_count
    assert report["points_at_infinity"] == report["unusable_points"] == 0
    assert sum(report["outcomes"].values()) == len(report["starts"])
    assert report["stop"] == "no_start_left"
    assert 0 < report["cover_share"] < 1
    for start, patch in zip(kept, cover.patches):
        passed = [z for z in start["sizes"] if z["outcome"] == "passed"]
        assert passed[-1]["half_extent"] == pytest.approx(patch.half_extent[0])
        assert start["kept_share"] >= 0.39

    # A reconstruction file is read within a workspace.
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    path = tmp_path / "cover.sfmr"
    cover.save(str(path))
    again = SfmrReconstruction.load(str(path))
    assert again.patch_surface_resolution == 24
    np.testing.assert_array_equal(np.asarray(again.patch_surface_status), 1)
    np.testing.assert_array_equal(again.patch_bitmaps, cover.patch_bitmaps)


def test_the_run_reports_its_stages(covered):
    _, report, events = covered
    phases = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert phases[:3] == ["read starts", "measure patches", "render patches"]
    counts = [e for e in events if isinstance(e, Event.Count) and e.unit == "points"]
    assert counts[-1].done == counts[-1].total == report["candidates"]


def test_a_keyword_reaches_the_run(few, images, covered):
    _, strict = build_patch_cover(few, images, min_kept_share=1.0)
    assert strict["outcomes"]["little_kept"] > covered[1]["outcomes"]["little_kept"]


def test_a_refused_run_raises(few, images):
    with pytest.raises(ValueError, match="min_zncc is 2"):
        build_patch_cover(few, images, min_zncc=2.0)
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        build_patch_cover(few, images, progress=progress)
