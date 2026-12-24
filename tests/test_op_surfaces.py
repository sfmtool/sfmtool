# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Every registered op can be run from Python and from ``sfm xform``, or this
file says why not (``specs/ops.md`` § "The surfaces"). An op added to the
registry fails here until it is on both surfaces or has a reason. The viewer's
menu and its MCP tools are gone through by two Rust tests of ``sfm-explorer``,
``every_op_is_on_the_menu_or_says_why_not`` and ``every_op_has_a_tool``."""

import numpy as np
import pytest

from sfmtool import bench, ops
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.xform import OpTransform
from sfmtool.xform._arg_parser import parse_transform_args

from .conftest import SEOUL_BULL_GROUND_TRUTH, with_shortened_tracks

# The ops that `sfmtool.ops.run` refuses, and the function that does the same.
PYTHON_FUNCTIONS = {
    "grown_plane_normal": bench.grown_plane_normal,
    "pairwise_flow_normal": bench.pairwise_flow_normal,
    "masked_plane_normal": bench.masked_plane_normal,
}

# The option that runs each op.
XFORM_OPTIONS = {
    "refine_all_normals": "--refine-normals",
    "expand_all_track_views": "--expand-track-views",
    "prune_covered_observations": "--prune-covered-observations",
}

ONE_TRACK = (
    "it turns one track on the bench, which `sfm xform` does not have; "
    "--refine-normals runs it on every point"
)
NOT_IN_XFORM = {
    "grown_plane_normal": ONE_TRACK,
    "pairwise_flow_normal": ONE_TRACK,
    "masked_plane_normal": ONE_TRACK,
}


def _run_takes(op_id: str, edited: EditedReconstruction) -> bool:
    """Whether `sfmtool.ops.run` runs the op: it reads the settings only of one
    it does, so a setting that no op has is what it refuses there."""
    with pytest.raises(ValueError) as raised:
        ops.run(op_id, edited, {"no_such_setting": 1})
    return "`params.no_such_setting`: unknown key" in str(raised.value)


def test_every_op_runs_from_python():
    edited = EditedReconstruction(SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)))
    not_run = {op_id for op_id in ops.OPS if not _run_takes(op_id, edited)}
    assert not_run == set(PYTHON_FUNCTIONS)
    # The refusal sends the caller to `sfmtool.bench`.
    assert all(f.__module__ == "sfmtool.bench" for f in PYTHON_FUNCTIONS.values())


def test_every_op_runs_from_xform_or_says_why_not():
    assert set(XFORM_OPTIONS) | set(NOT_IN_XFORM) == set(ops.OPS)
    assert not set(XFORM_OPTIONS) & set(NOT_IN_XFORM)
    for op_id, option in XFORM_OPTIONS.items():
        (step,) = parse_transform_args([option])
        assert type(step) is OpTransform
        assert step.op_id == op_id
    # The reason given for a normal op is that `--refine-normals` takes it.
    for op_id in NOT_IN_XFORM:
        (step,) = parse_transform_args(["--refine-normals", op_id])
        assert step.params["normal"]["op"] == op_id


@pytest.mark.parametrize("op_id", XFORM_OPTIONS)
def test_an_op_does_the_same_from_xform_as_from_python(op_id, capsys):
    """Read in place from the checked-in ground truth, never written. The two
    surfaces read the photographs themselves, where the op reads any."""
    recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    if ops.op_info(op_id)["reads"]:
        # A few points, since a run on them costs more than a prune of them all.
        recon, _ = with_shortened_tracks(recon)
    (step,) = parse_transform_args([XFORM_OPTIONS[op_id]])
    out = step.apply(recon)
    done = ops.run(op_id, EditedReconstruction(recon), step.params)
    assert done.changed, "test setup: the run changes nothing"
    # A run that takes longer than 5 s prints how far it is on lines before.
    assert capsys.readouterr().out.splitlines()[-1] == f"  {done.outcome}"
    expected = done.reconstruction.materialize()[0]
    for column in (
        "positions_xyzw",
        "normals",
        "colors",
        "track_image_indexes",
        "track_point_indexes",
        "keypoints_xy",
    ):
        np.testing.assert_array_equal(getattr(out, column), getattr(expected, column))
