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
from sfmtool.strips._solve import _SolveStrips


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


@pytest.mark.parametrize(
    "args",
    [
        ["to-colmap-bin", "SFMR", "OUT"],
        ["heatmap", "SFMR", "-o", "OUT", "--metric", "tracks"],
        ["undistort", "SFMR", "-o", "OUT"],
        ["densify", "SFMR", "OUT.sfmr"],
        ["compare", "SFMR", "SFMR", "--by-coordinate"],
        ["compare", "SFMR", "SFMR", "--strips", "OUT.png"]
        + ["--strips-rank", "feature-size"],
        ["xform", "SFMR", "OUT.sfmr", "--remove-large-features", "4"],
    ],
    ids=lambda args: " ".join(a for a in args if a.islower() or a.startswith("--")),
)
def test_a_command_refuses_the_features_of_another_extraction(
    args, other_extraction, tmp_path
):
    sfmr, sift = other_extraction
    args = [
        a.replace("SFMR", str(sfmr)).replace("OUT", str(tmp_path / "out")) for a in args
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1, result.output
    assert f"{sift} is not the one the reconstruction was built from" in result.output
    assert result.output.count(str(sift)) == 1
    assert list(tmp_path.rglob("*")) == []
    # densify: before the matching, not in the export that follows it.
    assert "Finding covisibility pairs" not in result.output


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


def test_strip_feature_sizes_refuse_the_features_of_another_extraction(
    other_extraction,
):
    """The command's point matching refuses the file first, so this reader is
    called on its own."""
    sfmr, sift = other_extraction
    recon = SfmrReconstruction.load(sfmr)
    strips = _SolveStrips(recon, sfmr.parent, patch=8, extent_factor=5.0)
    image = next(i for i, name in enumerate(recon.image_names) if "_01." in name)
    with pytest.raises(ValueError, match="is not the one the reconstruction") as e:
        strips._image_feature_sizes(image)
    assert str(e.value).count(str(sift)) == 1
    assert (strips._image_feature_sizes(image + 1) > 0).all()
