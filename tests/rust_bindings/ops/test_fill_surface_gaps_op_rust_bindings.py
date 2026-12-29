# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops.fill_surface_gaps``: it gives what
``sfmtool.bench.fill_surface_gaps`` gives on the value with its pending edits
merged, and refuses what it cannot run on.

The input is five points of the seoul_bull ground truth, read in place and never
written: two neighbours whose gap a fill-in goes in, the point at infinity and
two others, each finite one with its flat square marked measured, which reads no
photograph.
"""

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.bench import fill_surface_gaps
from sfmtool.fileio import read_image_rgb
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

# Of these, 27 and 34 are the two neighbours, and 222 is at infinity.
POINTS = [3, 27, 34, 200, 222]


@pytest.fixture(scope="module")
def few():
    recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    mask = np.zeros(recon.point_count, dtype=bool)
    mask[POINTS] = True
    return recon.filter_points_by_mask(mask)


@pytest.fixture(scope="module")
def surfaced(few):
    recon = few.to_patch_surfaces()
    status = recon.patch_surface_status.copy()
    status[~np.asarray(recon.point_is_at_infinity)] = 1
    return recon.clone_with_changes(
        patch_height_codes_y_x=recon.patch_height_codes_y_x,
        patch_visibility_y_x_bits=recon.patch_visibility_y_x_bits,
        patch_surface_status=status,
    )


@pytest.fixture(scope="module")
def images(few):
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in few.image_names]


def _counts(report):
    """What the op's values and the binding's report both say under one name."""
    return {
        name: report[name]
        for name in (
            "points_at_infinity",
            "unmeasured_points",
            "candidate_pairs",
            "refusals",
            "accepted",
            "dropped",
            "drops",
            "colour_test",
        )
    }


@pytest.mark.parametrize("pending", [False, True])
def test_the_op_gives_what_the_bench_function_gives(pending, surfaced, images):
    edited = EditedReconstruction(surfaced)
    if pending:
        edited.delete_point(3)
    merged = edited.materialize()[0]
    want, report = fill_surface_gaps(merged, images, max_fits=3)
    assert report["accepted"] == 1 and report["points_at_infinity"] == 1

    done = ops.fill_surface_gaps(edited, max_fits=3, images=images)
    assert done.changed
    assert _counts(done.values) == _counts(report)
    (site,), (expected,) = done.values["sites"], report["sites"]
    assert tuple(site["neighbours"]) == expected["neighbours"]
    assert site["outcome"]["kind"] == "accepted"
    assert site["outcome"]["point"] == expected["point"] == merged.point_count
    assert done.reconstruction.deleted_count == 0
    out = done.reconstruction.materialize()[0]
    for column in (
        "positions_xyzw",
        "normals",
        "keypoints_xy",
        "patch_height_codes_y_x",
    ):
        np.testing.assert_array_equal(getattr(out, column), getattr(want, column))
    last = len(POINTS) - 1
    assert done.map.forward(last) == last - pending
    assert done.outcome.startswith("1 fill-in written at 1 site of ")
    assert done.label("bull") == "Filled the surface gaps of bull"


def test_a_run_that_writes_none_gives_no_pending_edits(few, images):
    edited = EditedReconstruction(few.to_patch_surfaces())
    done = ops.fill_surface_gaps(edited, images=images)
    assert not done.changed
    edited.delete_point(0)
    done = ops.fill_surface_gaps(edited, images=images)
    assert done.changed
    assert done.reconstruction.deleted_count == 0
    assert done.reconstruction.materialize()[0].point_count == len(POINTS) - 1
    assert done.values["accepted"] == 0 and done.values["sites"] == []


def test_what_the_op_refuses(few, surfaced):
    """Before a photograph is read, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    with pytest.raises(ops.OpRefusedError, match="holds no patch surface"):
        ops.fill_surface_gaps(EditedReconstruction(few), progress=progress)
    edited = EditedReconstruction(surfaced)
    for settings, says in [
        ({"keypoint_sigma_px": 0}, "keypoint_sigma_px is 0, and it must be"),
        ({"min_views": 1}, "`min_views`: 1 is outside the range"),
        ({"max_separation": 1}, "min_separation or more"),
        ({"colour_reading": True}, "`colour_reading`: unknown key"),
    ]:
        with pytest.raises(ops.OpRefusedError) as raised:
            ops.fill_surface_gaps(edited, **settings, progress=progress)
        assert says in str(raised.value)
    with pytest.raises(InterruptedError):
        ops.fill_surface_gaps(edited, progress=progress)
