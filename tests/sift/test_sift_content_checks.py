# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Commands that look a feature up by its index refuse a ``.sift`` file that is
not the one the reconstruction was built from."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_sift, write_sift
from sfmtool.merge.reconstructions import _check_inputs
from sfmtool.reconstruction import SfmrReconstruction

from ..conftest import (
    file_bytes,
    picture_bytes,
    rewrite_sfmr_as_version_16_without_keypoints,
)


@pytest.fixture(scope="module")
def other_extraction(seoul_bull_workspace_once, tmp_path_factory) -> tuple[Path, Path]:
    """A copy of the workspace in which one image's ``.sift`` file holds the
    same features in reverse order: the ``.sfmr`` and that ``.sift`` file."""
    workspace = tmp_path_factory.mktemp("other_extraction") / "ws"
    shutil.copytree(seoul_bull_workspace_once.parent, workspace)
    sift = next(workspace.rglob("*_01.jpg.sift"))
    data = read_sift(str(sift))
    for key in ("positions_xy", "affine_shapes", "descriptors"):
        data[key] = np.ascontiguousarray(data[key][::-1])
    sift.unlink()
    write_sift(str(sift), data)
    return workspace / seoul_bull_workspace_once.name, sift


def _run(args, sfmr, tmp_path):
    args = [
        a.replace("SFMR", str(sfmr)).replace("OUT", str(tmp_path / "out")) for a in args
    ]
    return CliRunner().invoke(main, args)


def _args_id(args):
    return " ".join(a for a in args if a.islower() or a.startswith("--"))


def _assert_refused(result, sift, tmp_path):
    assert result.exit_code == 1, result.output
    assert f"{sift} is not the one the reconstruction was built from" in result.output
    assert result.output.count(str(sift)) == 1
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.parametrize(
    "args",
    [
        ["to-colmap-bin", "SFMR", "OUT"],
        ["undistort", "SFMR", "-o", "OUT"],
        ["densify", "SFMR", "OUT.sfmr"],
        ["compare", "SFMR", "SFMR", "--strips", "OUT.png"]
        + ["--strips-rank", "feature-size"],
        ["xform", "SFMR", "OUT.sfmr", "--remove-large-features", "4"],
    ],
    ids=_args_id,
)
def test_a_command_refuses_the_features_of_another_extraction(
    args, other_extraction, tmp_path
):
    sfmr, sift = other_extraction
    result = _run(args, sfmr, tmp_path)
    _assert_refused(result, sift, tmp_path)
    # densify: before the matching, not in the export that follows it.
    assert "Finding covisibility pairs" not in result.output


@pytest.fixture(scope="module")
def without_keypoints(other_extraction) -> Path:
    """The reconstruction as a version 16 file without inline keypoints, which
    its load cannot fill from the ``.sift`` files."""
    sfmr, _ = other_extraction
    path = sfmr.with_name("without_keypoints.sfmr")
    rewrite_sfmr_as_version_16_without_keypoints(sfmr, path)
    assert SfmrReconstruction.load(path).keypoints_xy is None
    return path


_POSITIONS_ONLY = [
    ["heatmap", "SFMR", "-o", "OUT", "--metric", "tracks"],
    ["compare", "SFMR", "SFMR", "--by-coordinate"],
    ["compare", "SFMR", "SFMR", "--strips", "OUT.png"],
]


@pytest.mark.parametrize("args", _POSITIONS_ONLY, ids=_args_id)
def test_a_command_that_needs_only_positions_refuses_without_inline_keypoints(
    args, other_extraction, without_keypoints, tmp_path
):
    _assert_refused(
        _run(args, without_keypoints, tmp_path), other_extraction[1], tmp_path
    )


@pytest.mark.parametrize("args", _POSITIONS_ONLY[:2], ids=_args_id)
def test_a_command_that_needs_only_positions_takes_the_inline_keypoints(
    args, seoul_bull_workspace_once, other_extraction, tmp_path
):
    """The other extraction changes nothing: the output is that of the
    workspace with the right files."""
    outputs = []
    for name, sfmr in [
        ("right", seoul_bull_workspace_once),
        ("other", other_extraction[0]),
    ]:
        (tmp_path / name).mkdir()
        result = _run(args, sfmr, tmp_path / name)
        assert result.exit_code == 0, result.output
        matches = [line for line in result.output.splitlines() if "point pairs" in line]
        outputs.append((matches, file_bytes(tmp_path / name)))
    assert outputs[0] == outputs[1]
    point_count = SfmrReconstruction.load(seoul_bull_workspace_once).point_count
    matches, files = outputs[0]
    if args[0] == "heatmap":
        assert len(picture_bytes(tmp_path / "right" / "out")) == 17
    else:
        # Not every point: a mutual nearest keypoint is one point's only.
        (line,) = matches
        assert int(line.split(":")[1]) > 0.9 * point_count


def test_merge_refuses_inputs_built_from_different_sift_files(
    seoul_bull_workspace_once,
):
    """Whatever file is on disk now, their feature indexes name different
    features. Inputs that record the same files are accepted."""
    recon = SfmrReconstruction.load(seoul_bull_workspace_once)
    labels = ["input 1", "input 2"]
    _check_inputs([recon, recon], labels)
    hashes = [bytes(h) for h in recon.sift_content_hashes]
    hashes[3] = bytes(16)
    other = recon.clone_with_changes(sift_content_hashes=hashes)
    with pytest.raises(ValueError, match="Input 1 and input 2 were built from") as e:
        _check_inputs([recon, other], labels)
    assert recon.image_names[3] in str(e.value)
