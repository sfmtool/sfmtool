# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The searches and patterns that choose images leave out the drawings of
`sfm sift --draw`, print how many, and use a drawing that is named directly.

The rule for the names is tested in `sfmtool_core::workspace::photograph_files`,
the directory search in `test_filenames.py`, and `sfm sift` in
`sift/test_sift_draw.py`.
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

import sfmtool._commands.pick_images as pick_images_command
from sfmtool._commands._range_options import (
    matches_image_filter,
    parse_image_selection,
    reconstruction_list_indices,
)
from sfmtool.cli import main
from sfmtool.fileio import read_camrig
from sfmtool.workspace import NAMED_IMAGE_LISTS_FILE_NAME, PHOTOGRAPH_EXTENSIONS

PHOTOS = [f"b/f_{i}.jpg" for i in (1, 2, 3, 4)]
# Sorted before the photographs, so a slice that counted them would differ.
DRAWINGS = ["a/f_1.sift.jpg", "a/f_2.SIFT.JPG"]


@pytest.fixture(scope="module")
def photo(tmp_path_factory) -> Path:
    """An 8 x 4 image, which every image file of these tests is a copy of."""
    path = tmp_path_factory.mktemp("photo") / "p.jpg"
    assert cv2.imwrite(str(path), np.zeros((4, 8, 3), np.uint8))
    return path


@pytest.fixture
def workspace(tmp_path, photo, monkeypatch) -> Path:
    """The photographs and drawings, and a list of both in path order and one
    of the drawings, in the current directory."""
    for name in (*PHOTOS, *DRAWINGS):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(photo, tmp_path / name)
    (tmp_path / ".sfm-workspace.json").write_text('{"version": 2}')
    lists = {"all": [{"pattern": "*/*"}], "drawings": [{"pattern": "a/*"}]}
    (tmp_path / NAMED_IMAGE_LISTS_FILE_NAME).write_text(
        json.dumps({"version": 1, "named_image_lists": lists})
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def chosen(monkeypatch) -> list[Path]:
    """The images the last `match`, `solve`, `motion` or `pick-images` run
    handed to its work, which is replaced."""
    images: list[Path] = []

    def record(paths, *_args, **_kwargs):
        images[:] = paths
        return []

    monkeypatch.setattr("sfmtool.feature_match._run._run_matching", record)
    monkeypatch.setattr("sfmtool._solve_driver._run_sfm", record)
    monkeypatch.setattr("sfmtool.motion.image_sequence.analyze_image_sequence", record)
    return images


def run(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


COMMANDS = pytest.mark.parametrize(
    "command", [["match", "--exhaustive"], ["solve", "-i"], ["motion"]], ids=str
)


@COMMANDS
def test_a_directory_and_a_list_give_the_photographs(workspace, chosen, command):
    def names():
        return sorted(p.relative_to(workspace).as_posix() for p in chosen)

    for args, expected in (
        ([workspace], PHOTOS),
        (["-r", "all"], PHOTOS),
        (["-r", "all[:3]"], PHOTOS[:3]),
    ):
        result = run(*command, *args)
        assert result.exit_code == 0, result.output
        assert names() == expected
        assert result.output.count("Left out 2 drawing(s) of `sfm sift --draw`") == 1

    for args in ([workspace / "a"], ["-r", "drawings"]):
        result = run(*command, *args)
        assert result.exit_code != 0
        assert "all drawings of `sfm sift --draw`" in result.output


def test_a_drawing_named_directly_is_used(workspace, chosen):
    for command in (["match", "--exhaustive"], ["solve", "-i"]):
        result = run(*command, *PHOTOS[:2], DRAWINGS[0])
        assert result.exit_code == 0, result.output
        assert [p.name for p in chosen] == ["f_1.jpg", "f_2.jpg", "f_1.sift.jpg"]
        assert "Left out" not in result.output


def test_pick_images_takes_the_photographs(workspace, monkeypatch):
    """The count is printed under the sequences; the walk's set-up, which comes
    next, is stopped."""
    grouped = []

    def stop(sequences, *_args):
        grouped.extend(sequences)
        raise pick_images_command.click.ClickException("stopped")

    monkeypatch.setattr("sfmtool._pick_images.capture_sequences", stop)
    (workspace / ".sfm-workspace.json").unlink()
    assert run("ws", "init", ".").exit_code == 0
    for args in (["."], ["-r", "all[:3]"]):
        grouped.clear()
        result = run("pick-images", *args)
        assert "Error: stopped" in result.output
        assert [s.name for s in grouped] == ["b/f_%d.jpg"]
        assert len(grouped[0].numbers) == (3 if "-r" in args else 4)
        assert "Left out 2 drawing(s)" in result.output


@pytest.mark.parametrize("flag", [[], ["--check"]])
def test_ws_mipmaps_counts_the_photographs(workspace, flag):
    result = run("ws", "mipmaps", *flag, ".")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("Images: 4,")
    assert lines[1].startswith("Left out 2 drawing(s)")


def test_a_camrig_pattern_matches_no_drawing(workspace):
    """`create` refuses a file that is not an image, not a drawing, and what it
    counts is what a solve then covers, since both match patterns through
    `camrig/pattern.py`."""
    create = ["camrig", "create"]
    params = ["--camera-model", "PINHOLE", "--params", "8,8,4,2"]
    # A pattern that matches nothing in the current directory, since on Windows
    # Click expands one that does.
    out = workspace.parent / f"{workspace.name}.camrig"
    pattern = f"{workspace.name}/*/*.jpg"
    result = run(*create, pattern, out, *params)
    assert result.exit_code == 0, result.output
    assert "  images:   4\n  Left out 2 drawing(s)" in result.output
    out.unlink()

    result = run(*create, f"{workspace.name}/a/*", out, *params)
    assert result.exit_code == 1
    assert "all drawings of `sfm sift --draw`" in result.output
    assert not out.exists()


def test_camrig_cp_gives_the_sensors_their_photographs(workspace, photo):
    """Drawings beside the photographs would be a second sequence, and unnumbered."""
    for name in ("b/f_1.sift.jpg", "c/f_1.jpg", "c/f_2.jpg", "c/f_3.jpg", "c/f_4.jpg"):
        (workspace / name).parent.mkdir(exist_ok=True)
        shutil.copy(photo, workspace / name)
    config = workspace / "rig_config.json"

    def cp(second: str):
        sensors = [
            {"image_prefix": "b/", "ref_sensor": True},
            {"image_prefix": second, "cam_from_rig_rotation": [1, 0, 0, 0]},
        ]
        config.write_text(json.dumps([{"cameras": sensors}]))
        return run("camrig", "cp", config, "r.camrig")

    result = cp("c/")
    assert result.exit_code == 0, result.output
    assert "2 sensors, 4 frames" in result.output
    assert "  Left out 1 drawing(s)" in result.output
    patterns = read_camrig("r.camrig")["sensor_image_patterns"]
    assert patterns == ["b/f_%d.jpg", "c/f_%d.jpg"]

    result = cp("a/")
    assert result.exit_code == 1
    assert "whose paths start with 'a/' are all drawings" in result.output


def test_pano2rig_converts_the_photographs(workspace):
    shutil.copy(DRAWINGS[0], "b")
    result = run("pano2rig", "b", "-o", "faces", "--face-size", "2")
    assert result.exit_code == 0, result.output
    assert "from 4 panoramas" in result.output
    assert "Left out 1 drawing(s)" in result.output
    result = run("pano2rig", "a", "-o", "other")
    assert result.exit_code == 1
    assert "all drawings of `sfm sift --draw`" in result.output
    assert not Path("other").exists()


@pytest.mark.parametrize("value, count", [("all", 4), ("all[:3]", 3)])
def test_a_list_keeps_no_drawing_of_a_matches_file_or_a_reconstruction(
    workspace, value, count
):
    """Files written before drawings were left out can hold them as images."""
    selection = parse_image_selection((value,))
    names = [*DRAWINGS, *PHOTOS]
    kept = [names.index(name) for name in PHOTOS[:count]]

    lines = []
    image_filter = matches_image_filter(
        selection, "m.matches", extensions=PHOTOGRAPH_EXTENSIONS, echo=lines.append
    )
    assert image_filter.keep(workspace, names) == kept
    recon = SimpleNamespace(workspace_dir=workspace, image_names=names)
    assert reconstruction_list_indices(recon, selection, "r.sfmr", lines.append) == kept
    assert [line.startswith("Left out 2 drawing(s)") for line in lines] == [True] * 2
