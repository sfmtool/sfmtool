# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Which features `sfm sift --draw --filter-sfm` draws, and what it refuses."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.sift.file import (
    get_sift_path_from_recon,
    get_used_features_from_reconstruction,
)

from ..conftest import link_directory, picture_bytes


def _draw(out: Path, sfmr: Path, *options: str | Path):
    args = ["sift", "--draw", out, "--filter-sfm", sfmr, *options]
    return CliRunner().invoke(main, [str(arg) for arg in args])


def _drew(recon: SfmrReconstruction, index: int) -> str:
    """The line for image ``index`` when the features drawn are its tracks'."""
    count = np.count_nonzero(np.asarray(recon.track_image_indexes) == index)
    assert count > 0
    return f"Drew {count} features on {Path(recon.image_names[index]).name}"


def test_an_image_in_a_linked_folder_is_found(seoul_bull_workspace, tmp_path):
    """Also when the workspace is reached through another link."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    workspace = seoul_bull_workspace.parent
    images = workspace / "test_17_image"
    storage = tmp_path / "storage"
    shutil.move(images, storage)
    link_directory(storage, images)
    link_directory(workspace, tmp_path / "short")
    for i, root in enumerate((workspace, tmp_path / "short")):
        out = tmp_path / f"out{i}"
        image = root / recon.image_names[0]
        result = _draw(out, seoul_bull_workspace, image)
        assert result.exit_code == 0, result.output
        assert _drew(recon, 0) in result.output
        assert len(picture_bytes(out)) == 1


def test_images_that_are_not_of_the_reconstruction(seoul_bull_workspace, tmp_path):
    """One outside its workspace is an error, and one inside it is drawn with no
    features, though both have the file name of an image of it."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    images = seoul_bull_workspace.parent / "test_17_image"
    image = Path(recon.image_names[0]).name
    sift = get_sift_path_from_recon(recon, recon.image_names[0])
    for root in (tmp_path / "copy", seoul_bull_workspace.parent / "copy"):
        (root / sift.relative_to(images)).parent.mkdir(parents=True)
        shutil.copy(sift, root / sift.relative_to(images))
        shutil.copy(images / image, root / image)

    out = tmp_path / "out"
    outside = tmp_path / "copy" / image
    result = _draw(out, seoul_bull_workspace, outside, "--tool", "sfmtool")
    assert result.exit_code == 1
    assert f"'{outside}' is outside the reconstruction's workspace" in result.output
    assert picture_bytes(out) == {}

    inside = seoul_bull_workspace.parent / "copy" / image
    result = _draw(out, seoul_bull_workspace, inside)
    assert result.exit_code == 0, result.output
    assert f"{inside} not found in reconstruction" in result.output
    assert f"Drew 0 features on {image}" in result.output


def test_the_used_features_of_an_image(seoul_bull_workspace, tmp_path):
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    workspace = seoul_bull_workspace.parent
    of_image = np.asarray(recon.track_image_indexes) == 1
    expected = np.asarray(recon.track_feature_indexes)[of_image]
    assert len(expected) > 0
    used = get_used_features_from_reconstruction(
        recon, workspace / recon.image_names[1]
    )
    np.testing.assert_array_equal(used, expected)

    other = workspace / "copy" / Path(recon.image_names[1]).name
    assert len(get_used_features_from_reconstruction(recon, other)) == 0
    with pytest.raises(ValueError, match="outside the reconstruction's workspace"):
        get_used_features_from_reconstruction(recon, tmp_path / "elsewhere.jpg")


def test_a_sift_file_of_another_extraction_is_refused(seoul_bull_workspace, tmp_path):
    """The other image is still drawn."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    changed = get_sift_path_from_recon(recon, recon.image_names[1])
    # With more features, so that no index of a track is out of its range.
    shutil.copy(get_sift_path_from_recon(recon, recon.image_names[0]), changed)
    images = [seoul_bull_workspace.parent / name for name in recon.image_names[:2]]
    out = tmp_path / "out"
    result = _draw(out, seoul_bull_workspace, *images)
    assert result.exit_code == 1
    assert f"{changed} is not the one the reconstruction" in result.output
    assert _drew(recon, 0) in result.output
    assert "Drew 1 of 2 images" in result.output
    assert list(picture_bytes(out)) == ["seoul_bull_sculpture_01.sift.jpg"]


def test_the_files_the_reconstruction_records_are_drawn(seoul_bull_workspace, tmp_path):
    """Not those of the folder the workspace or `--tool` names."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    marker = seoul_bull_workspace.parent / ".sfm-workspace.json"
    settings = json.loads(marker.read_text())
    settings["feature_prefix_dir"] = "features/other"
    marker.write_text(json.dumps(settings))
    image = seoul_bull_workspace.parent / recon.image_names[0]
    for i, options in enumerate(((), ("--tool", "opencv"))):
        result = _draw(tmp_path / f"out{i}", seoul_bull_workspace, image, *options)
        assert result.exit_code == 0, result.output
        assert _drew(recon, 0) in result.output


def test_an_embedded_patches_reconstruction_is_refused(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    out = tmp_path / "out"
    image = seoul_bull_ground_truth_sfmr.parent / "seoul_bull_sculpture_01.jpg"
    result = _draw(out, seoul_bull_ground_truth_sfmr, image)
    assert result.exit_code == 2
    assert "requires a sift_files reconstruction" in result.output
    assert "embedded_patches" in result.output
    assert not out.exists()
