# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops.build_patch_cover``: it gives what
``sfmtool.bench.build_patch_cover`` gives on the value with its pending edits
merged, and refuses what it cannot run on.

The input is the four points of the seoul_bull ground truth that the most images
observe, read in place and never written.
"""

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.bench import build_patch_cover
from sfmtool.fileio import read_image_rgb
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def few():
    recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    counts = np.bincount(recon.track_point_indexes, minlength=recon.point_count)
    counts[recon.positions_xyzw[:, 3] == 0] = 0
    mask = np.zeros(recon.point_count, bool)
    mask[np.argsort(-counts, kind="stable")[:4]] = True
    return recon.filter_points_by_mask(mask)


@pytest.fixture(scope="module")
def images(few):
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in few.image_names]


@pytest.mark.parametrize("pending", [False, True])
def test_the_op_gives_what_the_bench_function_gives(pending, few, images):
    edited = EditedReconstruction(few)
    if pending:
        edited.delete_point(0)
    merged = edited.materialize()[0]
    want, report = build_patch_cover(merged, images)
    assert report["patches"] > 0

    done = ops.build_patch_cover(edited, images=images)
    assert done.changed
    out = done.reconstruction.materialize()[0]
    assert out.image_names == few.image_names
    for column in (
        "positions_xyzw",
        "normals",
        "keypoints_xy",
        "patch_height_codes_y_x",
        "quaternions_wxyz",
    ):
        np.testing.assert_array_equal(getattr(out, column), getattr(want, column))
    # No point of the input is one of the cover's.
    assert [done.map.forward(i) for i in range(4)] == [None] * 4

    values = done.values
    for name in (
        "points_at_infinity",
        "unusable_points",
        "candidates",
        "patches",
        "measured_starts",
        "outcomes",
        "cover_share",
    ):
        assert values[name] == report[name]
    assert [s["outcome"]["kind"] for s in values["starts"]] == [
        s["outcome"] for s in report["starts"]
    ]
    patches = report["patches"]
    assert done.outcome.startswith(f"{patches} patch")
    assert f"in the place of {merged.point_count} points" in done.outcome
    assert done.label("bull") == "Built a patch cover of bull"


def test_a_run_that_keeps_no_patch_keeps_the_points(few, images):
    """No patch has as many photographs as this asks for."""
    edited = EditedReconstruction(few)
    done = ops.build_patch_cover(edited, min_observations=1000, images=images)
    assert not done.changed
    assert done.values["patches"] == 0
    assert done.outcome.startswith("no patch was kept from ")
    assert done.reconstruction.materialize()[0].point_count == 4


def test_what_the_op_refuses(few):
    """Before a photograph is read, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    edited = EditedReconstruction(few)
    for settings, says in [
        ({"min_texel_px": 0}, "min_texel_px is 0"),
        ({"max_measuring_views": 1}, "`max_measuring_views`: 1 is outside the range"),
        ({"stop_starts": 0}, "`stop_starts`: 0 is outside the range"),
    ]:
        with pytest.raises(ops.OpRefusedError) as raised:
            ops.build_patch_cover(edited, **settings, progress=progress)
        assert says in str(raised.value)
    with pytest.raises(InterruptedError):
        ops.build_patch_cover(edited, progress=progress)
