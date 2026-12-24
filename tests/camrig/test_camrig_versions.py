# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The `.camrig` versions this build reads: versions 2 and 3. A version 1 file,
which no release wrote, is refused by every reader with one message, raised as
`OSError`, naming sfmtool 0.4.1 as the last release that reads it, and a
version above the current one is refused as unsupported. See
`specs/formats/camrig-file-format.md` § "Format versions"."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import (
    read_camrig,
    read_camrig_metadata,
    verify_camrig,
    write_camrig,
)
from sfmtool.spherical import SphericalTileRig

from ..conftest import TEST_DATA_DIR, relabel_camrig

KERRY_PARK_RIG = TEST_DATA_DIR / "images" / "kerry_park" / "kerry_park.camrig"

_READERS = [read_camrig, read_camrig_metadata, SphericalTileRig.read_camrig]


def _labelled(tmp_path: Path, version: int) -> Path:
    """A copy of the checked-in version 2 rig labelled `version`."""
    path = tmp_path / f"v{version}.camrig"
    shutil.copy(KERRY_PARK_RIG, path)
    relabel_camrig(path, version)
    return path


def test_a_version_1_file_is_refused_naming_the_last_release_that_reads_it(
    tmp_path,
):
    """Every reader refuses a version 1 file with one message, raised as
    `OSError`, `verify_camrig` reports it as the one error, and `sfm inspect`
    prints it."""
    path = _labelled(tmp_path, 1)
    message = (
        f"{path} is a version 1 .camrig file, and this sfmtool reads .camrig "
        "files of version 2 or later. sfmtool 0.4.1 is the last release that "
        "reads version 1: install it, run `sfm ws upgrade` on the workspace, "
        "then use the file with this release."
    )
    for read in _READERS:
        with pytest.raises(OSError) as raised:
            read(path)
        assert str(raised.value) == message, read
    assert verify_camrig(path) == (False, [message])
    result = CliRunner().invoke(main, ["inspect", str(path)])
    assert result.exit_code != 0
    assert "sfmtool 0.4.1 is the last release that reads version 1" in result.output


def test_a_version_above_the_current_one_is_refused_as_unsupported(tmp_path):
    """A version this build does not know yet is refused as unsupported,
    naming no release."""
    path = _labelled(tmp_path, 4)
    for read in _READERS:
        with pytest.raises(OSError, match="unsupported .camrig format version 4"):
            read(path)
    assert verify_camrig(path) == (
        False,
        [
            "Invalid format: unsupported .camrig format version 4 (this build "
            "reads versions 2 to 3)"
        ],
    )


@pytest.mark.parametrize("version", [2, 3])
def test_each_accepted_version_is_read(tmp_path, version):
    """The same file labelled with an accepted version reads, so the refusals above
    are the version's alone. (The relabelled `metadata.json` no longer matches
    its stored hash, which the readers do not check and `verify_camrig`
    does.)"""
    path = _labelled(tmp_path, version)
    assert read_camrig_metadata(path)["metadata"]["version"] == version
    assert read_camrig(path)["metadata"]["version"] == version


def test_a_version_2_equidistant_camera_reads_under_the_current_name(tmp_path):
    """`EQUIDISTANT_FISHEYE` in a version 2 file, as sfmtool 0.4.1 wrote it,
    reads as `SIMPLE_FISHEYE`; in a version 3 file it is refused."""
    camera = {
        "model": "SIMPLE_FISHEYE",
        "width": 640,
        "height": 480,
        "parameters": {
            "focal_length": 130.12345678901234,
            "principal_point_x": 321.5,
            "principal_point_y": 239.1,
        },
    }
    path = tmp_path / "rig.camrig"
    write_camrig(
        path=str(path),
        name="rig",
        rig_type="generic",
        cameras=[camera],
        sensor_image_patterns=["%04d.jpg"],
        camera_indexes=[0],
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        translations_xyz=np.zeros((1, 3)),
    )
    relabel_camrig(path, 2, camera_model="EQUIDISTANT_FISHEYE")
    assert read_camrig(path)["cameras"] == [camera]
    relabel_camrig(path, 3)
    with pytest.raises(OSError, match="this version names the same model"):
        read_camrig(path)


def test_a_version_2_panorama_is_read_if_it_is_the_full_sphere(tmp_path):
    """An `EQUIRECTANGULAR` camera of a version 2 file, whose four values
    sfmtool 0.4.1 wrote, reads as the panorama of its image size; one that
    covers part of the sphere is refused, as the four values are in version 3."""
    full = {
        "focal_length_x": 640 / (2 * np.pi),
        "focal_length_y": 320 / np.pi,
        "principal_point_x": 320.0,
        "principal_point_y": 160.0,
    }
    camera = {
        "model": "EQUIRECTANGULAR",
        "width": 640,
        "height": 320,
        "parameters": {},
    }
    path = tmp_path / "rig.camrig"
    write_camrig(
        path=str(path),
        name="rig",
        rig_type="generic",
        cameras=[camera],
        sensor_image_patterns=["%04d.jpg"],
        camera_indexes=[0],
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        translations_xyz=np.zeros((1, 3)),
    )
    assert read_camrig(path)["cameras"] == [camera]
    relabel_camrig(path, 2, "EQUIRECTANGULAR", full)
    assert read_camrig(path)["cameras"] == [camera]
    relabel_camrig(path, 3)
    with pytest.raises(OSError, match="camera 0 .*has no parameters in this format"):
        read_camrig(path)
    partial = dict(full, focal_length_x=full["focal_length_x"] * 2)
    relabel_camrig(path, 2, "EQUIRECTANGULAR", partial)
    with pytest.raises(OSError, match="camera 0 .*partial panoramas are no longer"):
        read_camrig(path)
