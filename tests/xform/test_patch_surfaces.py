# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``--to-patch-surfaces`` and ``--drop-patch-surfaces`` xform
steps: the chain that converts a reconstruction to patch surfaces and refines
its normals with the masked-plane normal stores the surfaces it measures, and
the drop discards them. See
specs/cli/reconstruction/xform/xform-command.md § "Representation"."""

import numpy as np
import pytest
import click
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import verify_sfmr
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import DropPatchSurfacesTransform, ToPatchSurfacesTransform
from sfmtool.xform._arg_parser import parse_transform_args

from ..conftest import SEOUL_BULL_DIR

# Point 197 of the v02 ground truth, which the masked-plane normal turns and
# measures a surface for that leaves some texels of its bitmap without
# colour, and point 264, its one point at infinity, which the step skips.
_POINTS = [197, 264]


def test_the_steps_parse_and_take_no_value():
    transforms = parse_transform_args(["--to-patch-surfaces", "--drop-patch-surfaces"])
    assert [type(t) for t in transforms] == [
        ToPatchSurfacesTransform,
        DropPatchSurfacesTransform,
    ]
    for option in ("--to-patch-surfaces", "--drop-patch-surfaces"):
        with pytest.raises(click.UsageError, match="does not take a value"):
            parse_transform_args([f"{option}=x"])


@pytest.fixture
def two_points(tmp_path):
    """Points 197 and 264 of seoul_bull's v02 ground truth, saved under
    ``tmp_path``; the saved file resolves its workspace, and so its
    photographs, in ``test-data``, which nothing here writes."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    mask = np.zeros(recon.point_count, dtype=bool)
    mask[_POINTS] = True
    path = tmp_path / "two.sfmr"
    recon.filter_points_by_mask(mask).save(str(path), operation="test subset")
    return path


def test_convert_then_masked_plane_stores_a_measured_surface(two_points):
    """``--add-patch-bitmaps resolution=16 --to-patch-surfaces
    --refine-normals`` in one command, the refinement's default step being the
    masked-plane normal: the finite point is
    measured, the point at infinity stays unmeasured, and the output
    verifies. ``--drop-patch-surfaces`` then discards the surfaces, saying how
    many were measured, and renders the measured point again on its flat
    square: its bitmap is the one a fresh flat render of the stored frames
    gives (``--drop-patch-bitmaps --add-patch-bitmaps``), with no texel
    without colour that render does not have, and its readings are not the
    surface's."""
    out = two_points.with_name("measured.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(two_points),
            str(out),
            "--add-patch-bitmaps",
            "resolution=16",
            "--to-patch-surfaces",
            "--refine-normals",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Converted to patch surfaces: 2 points unmeasured, 16x16 texels" in (
        result.output
    )
    assert "1 of them with a measured patch surface" in result.output
    measured = SfmrReconstruction.load(str(out))
    at_infinity = np.asarray(measured.point_is_at_infinity, dtype=bool)
    np.testing.assert_array_equal(
        measured.patch_surface_status, (~at_infinity).astype(np.uint8)
    )
    valid, errors = verify_sfmr(str(out))
    assert valid, errors
    # `sfm inspect` says which mode each file is in.
    inspect = CliRunner().invoke(main, ["inspect", str(out)])
    assert "Patch surfaces: 16x16" in inspect.output, inspect.output
    inspect = CliRunner().invoke(main, ["inspect", str(two_points)])
    assert "Patch surfaces: no" in inspect.output, inspect.output

    dropped = out.with_name("dropped.sfmr")
    result = CliRunner().invoke(
        main, ["xform", str(out), str(dropped), "--drop-patch-surfaces"]
    )
    assert result.exit_code == 0, result.output
    assert (
        "Dropped the patch surfaces of 2 points, discarding 1 measured surfaces; "
        "those points' bitmaps and readings were rendered again on the flat square"
    ) in result.output
    back = SfmrReconstruction.load(str(dropped))
    assert back.patch_surface_status is None
    # A fresh flat render of the same frames, from the same references.
    fresh = dropped.with_name("fresh.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(dropped),
            str(fresh),
            "--drop-patch-bitmaps",
            "--add-patch-bitmaps",
            "resolution=16",
        ],
    )
    assert result.exit_code == 0, result.output
    flat = SfmrReconstruction.load(str(fresh))
    finite = ~at_infinity
    np.testing.assert_array_equal(
        np.asarray(back.patch_bitmaps)[finite], np.asarray(flat.patch_bitmaps)[finite]
    )
    alpha = np.asarray(measured.patch_bitmaps)[finite][..., 3]
    assert (alpha == 0).sum() > (
        np.asarray(flat.patch_bitmaps)[finite][..., 3] == 0
    ).sum()
    kept = np.asarray(measured.track_point_indexes) == np.flatnonzero(finite)[0]
    assert not np.array_equal(
        np.asarray(back.observation_readings["plain_bitmap_zncc"])[kept],
        np.asarray(measured.observation_readings["plain_bitmap_zncc"])[kept],
    )
    inspect = CliRunner().invoke(main, ["inspect", "-v", str(dropped)])
    assert "  Patch surfaces: no" in inspect.output, inspect.output
    inspect = CliRunner().invoke(main, ["inspect", "-v", str(out)])
    assert "  Patch surfaces: 16x16" in inspect.output, inspect.output
    np.testing.assert_array_equal(back.normals, measured.normals)


def test_the_steps_on_a_reconstruction_already_in_or_out_of_the_mode(
    two_points, capsys
):
    """Converting twice is refused with the binding's sentence; dropping from
    a reconstruction that holds none is a no-op with one printed line, as
    the other drop steps are."""
    recon = SfmrReconstruction.load(str(two_points))
    assert DropPatchSurfacesTransform().apply(recon) is recon
    assert "No patch surfaces to drop" in capsys.readouterr().out
    surfaces = ToPatchSurfacesTransform().apply(recon)
    with pytest.raises(ValueError, match="already holds patch surfaces"):
        ToPatchSurfacesTransform().apply(surfaces)
