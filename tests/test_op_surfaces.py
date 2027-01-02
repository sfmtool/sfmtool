# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Every registered op can be run from Python and from ``sfm xform``, or this
file says why not (``specs/ops.md`` § "The surfaces"). An op added to the
registry fails here until it is on both surfaces or has a reason. The viewer's
menu and its MCP tools are gone through by two Rust tests of ``sfm-explorer``,
``every_op_is_on_the_menu_or_says_why_not`` and ``every_op_has_a_tool``."""

import shutil
from pathlib import Path

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool import bench, ops
from sfmtool.cli import main
from sfmtool.fileio import write_image_rgb
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.xform import (
    CalibrateColourModelTransform,
    DropColourModelTransform,
    DropPatchSurfacesTransform,
    FillSurfaceGapsTransform,
    OpTransform,
    ToPatchSurfacesTransform,
)
from sfmtool.xform._arg_parser import parse_transform_args

from .conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    with_shortened_tracks,
)

# The ops that `sfmtool.ops.run` refuses, since they take a track too, and the
# function that does the same.
PYTHON_FUNCTIONS = {
    "grown_plane_normal": bench.grown_plane_normal,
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
# The ops whose option has a transform of its own, on the method of
# `SfmrReconstruction`, or the function of `sfmtool.bench`, that calls what the op
# calls in core.
OWN_TRANSFORMS = {
    "convert_to_patch_surfaces": ("--to-patch-surfaces", ToPatchSurfacesTransform),
    "drop_patch_surfaces": ("--drop-patch-surfaces", DropPatchSurfacesTransform),
    "drop_colour_model": ("--drop-colour-model", DropColourModelTransform),
    "fill_surface_gaps": ("--fill-surface-gaps", FillSurfaceGapsTransform),
    "calibrate_colour_model": (
        "--calibrate-colour-model",
        CalibrateColourModelTransform,
    ),
    "calibrate_uncalibrated_images": (
        "--calibrate-colour-model=images=uncalibrated",
        CalibrateColourModelTransform,
    ),
}
OWN_TRANSFORM = (
    "its option prints other lines, and where the op refuses or goes on without a "
    "photograph it does something else"
)
NOT_IN_XFORM = {
    "grown_plane_normal": ONE_TRACK,
    "masked_plane_normal": ONE_TRACK,
    "resect_image": "it takes one image, and no `sfm xform` option edits one image",
    "build_patch_cover": "no `sfm xform` option replaces every point",
    **{op_id: OWN_TRANSFORM for op_id in OWN_TRANSFORMS},
    **dict.fromkeys(
        ("calibrate_colour_model", "calibrate_uncalibrated_images"),
        "one option runs either, by its images key, and an option names one op",
    ),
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
    # Each op it runs is also a function of the module, and no other op is.
    assert {op_id for op_id in ops.OPS if not hasattr(ops, op_id)} == not_run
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
    for op_id, reason in NOT_IN_XFORM.items():
        if reason is not ONE_TRACK:
            continue
        (step,) = parse_transform_args(["--refine-normals", op_id])
        assert step.params["normal"]["op"] == op_id
    for option, transform in OWN_TRANSFORMS.values():
        (step,) = parse_transform_args([option])
        assert type(step) is transform


@pytest.mark.parametrize("op_id", XFORM_OPTIONS)
def test_an_op_does_the_same_from_xform_as_from_python(
    op_id, capsys, seoul_bull_ground_truth_sfmr
):
    """On a copy of the ground truth, since an op that reads the SIFT index
    writes it to the workspace. The two surfaces read the photographs
    themselves."""
    recon = SfmrReconstruction.load(str(seoul_bull_ground_truth_sfmr))
    if op_id != "prune_covered_observations":
        # A few points, since the other ops cost much for each. The prune needs
        # them all, for one to cover another.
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


@pytest.fixture
def workspace(tmp_path):
    """A workspace in ``tmp_path`` with six points of the ground truth in it and
    no photographs: the reconstruction and its file."""
    for name in (".sfm-workspace.json", SEOUL_BULL_GROUND_TRUTH.name):
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    whole = SfmrReconstruction.load(str(tmp_path / SEOUL_BULL_GROUND_TRUTH.name))
    assert Path(whole.workspace_dir).samefile(tmp_path)
    recon, _ = with_shortened_tracks(whole)
    path = tmp_path / "few.sfmr"
    recon.save(str(path), operation="test subset")
    return recon, path


def _xform(path, *option):
    out = path.with_name("out.sfmr")
    result = CliRunner().invoke(main, ["xform", str(path), str(out), *option])
    assert not out.exists()
    return result


@pytest.mark.parametrize("option", XFORM_OPTIONS.values())
def test_a_reconstruction_the_op_refuses_is_a_usage_error(workspace, option):
    """An embedded_patches value with no patch frames, which no file holds,
    refused before a photograph is read, since the workspace holds none."""
    recon, _ = workspace
    (step,) = parse_transform_args([option])
    with pytest.raises(click.UsageError, match="patch frame") as raised:
        step.apply(recon.clone_with_changes(patches=None))
    # It is no sift_files reconstruction, so the conversion is no remedy.
    assert "--to-embedded-patches" not in str(raised.value)


@pytest.mark.parametrize("option", ["--refine-normals", "--expand-track-views"])
def test_a_photograph_of_another_size_is_a_failure_of_the_step(workspace, option):
    recon, path = workspace
    for name in recon.image_names:
        write_image_rgb(path.parent / name, np.zeros((8, 6, 3), np.uint8))
    result = _xform(path, option)
    assert result.exit_code == 1, result.output
    assert "is 6x8 but its camera is" in result.output


@pytest.mark.parametrize("option", ["--refine-normals", "--expand-track-views"])
def test_a_missing_photograph_is_a_failure_of_the_step(workspace, option):
    recon, path = workspace
    result = _xform(path, option)
    assert result.exit_code == 1, result.output
    assert any(name in result.output for name in recon.image_names)


@pytest.mark.parametrize("resolution, photographs", [(1000, False), (900, True)])
def test_a_run_too_large_for_memory_is_a_usage_error(
    workspace, resolution, photographs
):
    """Refused at 1000 before a photograph is read, so none is there, and at 900
    only once the photographs are read and known to be in colour."""
    recon, path = workspace
    settings = f"resolution={resolution},read_half_extents=8"
    if photographs:
        # Without them, the check passes and the read fails.
        result = _xform(path, "--refine-normals", settings)
        assert result.exit_code == 1, result.output
        for name in recon.image_names:
            shutil.copy(SEOUL_BULL_DIR / name, path.parent / name)
    result = _xform(path, "--refine-normals", settings)
    assert result.exit_code == 2, result.output
    assert "`resolution` is too large" in result.output
