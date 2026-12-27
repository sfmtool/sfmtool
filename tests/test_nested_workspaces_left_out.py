# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The searches and patterns that choose images leave out the ones of a
workspace nested below the directory searched, such as the output of `sfm
undistort`, print how many, and use them when the directory, the file or a
pattern names them.

The rule for a directory is tested in `sfmtool-archive-io`'s `workspace` module
and that for a named image list in `sfmtool_core::workspace::named_image_lists`.
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

import sfmtool.camrig.pattern as camrig_pattern
from sfmtool import _filenames
from sfmtool._commands._range_options import (
    matches_image_filter,
    parse_image_selection,
    reconstruction_list_indices,
)
from sfmtool._filenames import FoundFiles, LeftOut, find_files
from sfmtool.camrig.create import find_images
from sfmtool.camrig.pattern import match_pattern_and_left_out
from sfmtool.camrig.resolver import resolve_camrig_for_solve
from sfmtool.cli import main
from sfmtool.fileio import read_camrig, write_camrig
from sfmtool.workspace import (
    NAMED_IMAGE_LISTS_FILE_NAME,
    PHOTOGRAPH_EXTENSIONS,
    write_sfmtool_workspace_marker,
)

PHOTOS = [f"b/f_{i}.jpg" for i in (1, 2, 3, 4)]
# Sorted before the photographs, so a slice that counted them would differ.
NESTED = [f"a/pin/im/f_{i}.jpg" for i in (1, 2, 3)]
# A drawing in the nested workspace is not counted.
NESTED_DRAWING = "a/pin/im/f_1.sift.jpg"
LINE = "Left out 3 image(s) in nested workspaces, such as "


@pytest.fixture(scope="module")
def photo(tmp_path_factory) -> Path:
    """An 8 x 4 image, which every image file of these tests is a copy of."""
    path = tmp_path_factory.mktemp("photo") / "p.jpg"
    assert cv2.imwrite(str(path), np.zeros((4, 8, 3), np.uint8))
    return path


@pytest.fixture
def workspace(tmp_path, photo, monkeypatch) -> Path:
    """The workspace `ws`, the current directory, with the workspace `a/pin`
    nested in it, and lists that reach both, only the nested one by a wildcard,
    and only the nested one by its name."""
    root = tmp_path / "ws"
    for name in (*PHOTOS, *NESTED, NESTED_DRAWING):
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(photo, root / name)
    for directory in (root, root / "a/pin"):
        write_sfmtool_workspace_marker(directory)
    lists = {"all": "**/*", "wild": "a/**/*.jpg", "named": "a/pin/*/f_%d.jpg"}
    lists = {name: [{"pattern": pattern}] for name, pattern in lists.items()}
    (root / NAMED_IMAGE_LISTS_FILE_NAME).write_text(
        json.dumps({"version": 1, "named_image_lists": lists})
    )
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def chosen(monkeypatch) -> list[Path]:
    """The images the last `match`, `solve`, `motion` or `sift` run handed to
    its work, which is replaced."""
    images: list[Path] = []

    def record(paths, *_args, **_kwargs):
        images[:] = paths
        return []

    monkeypatch.setattr("sfmtool.feature_match._run._run_matching", record)
    monkeypatch.setattr("sfmtool._solve_driver._run_sfm", record)
    monkeypatch.setattr("sfmtool.motion.image_sequence.analyze_image_sequence", record)
    monkeypatch.setattr("sfmtool._commands.sift.image_files_to_sift_files", record)
    return images


def run(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


def test_a_search_takes_a_nested_workspace_only_when_it_is_named(
    workspace, monkeypatch
):
    asked = []
    real = _filenames.nested_workspace_of
    monkeypatch.setattr(
        _filenames,
        "nested_workspace_of",
        lambda directory, searched: (
            asked.append(directory) or real(directory, searched)
        ),
    )
    kinds = {"extensions": PHOTOGRAPH_EXTENSIONS}
    photos = [workspace / name for name in PHOTOS]
    nested = [workspace / name for name in NESTED]
    pin = workspace / "a/pin"

    def found(*paths, **kwargs):
        result = find_files(paths, **kinds, **kwargs)
        return FoundFiles(sorted(result.paths), result.left_out)

    assert found(workspace) == FoundFiles(photos, LeftOut(0, 3, pin))
    # Each directory is looked up once, not each file.
    assert sorted(asked) == [workspace / "a/pin/im", workspace / "b"]
    # Below a directory in no workspace, and one that is no workspace's root.
    above = found(workspace.parent)
    assert (above.paths, above.left_out.nested) == ([], 7)
    assert found(workspace / "a") == FoundFiles([], LeftOut(0, 3, pin))
    assert found(Path("a")) == FoundFiles([], LeftOut(0, 3, Path("a/pin")))
    # Named itself, or a directory in it, before or after the outer one.
    assert found(pin) == FoundFiles(nested, LeftOut(1))
    assert found(pin / "im") == FoundFiles(nested, LeftOut(1))
    for paths in ([workspace, pin], [pin, workspace]):
        assert found(*paths) == FoundFiles(sorted(photos + nested), LeftOut(1))
    # A file named itself is taken, and the filters come before the count.
    one = found(workspace, nested[0])
    assert one == FoundFiles(sorted([*photos, nested[0]]), LeftOut(0, 2, pin))
    assert found(workspace, numbers=[2]).left_out == LeftOut(0, 1, pin)


@pytest.mark.parametrize(
    "command",
    [["match", "--exhaustive"], ["solve", "-i"], ["motion"], ["sift", "--extract"]],
    ids=lambda command: command[0],
)
def test_the_commands_take_the_photographs_of_their_workspace(
    workspace, chosen, command
):
    def names():
        return sorted(p.absolute().relative_to(workspace).as_posix() for p in chosen)

    for args, expected in (
        (["."], PHOTOS),
        (["-r", "all"], PHOTOS),
        (["-r", "all[:3]"], PHOTOS[:3]),
    ):
        result = run(*command, *args)
        assert result.exit_code == 0, result.output
        assert names() == expected
        assert result.output.count(LINE) == 1, result.output
    for args in (["a/pin"], NESTED):
        result = run(*command, *args)
        assert result.exit_code == 0, result.output
        assert names() == NESTED
        assert LINE not in result.output
    result = run(*command, "-r", "named")
    assert result.exit_code == 0, result.output
    assert names() == NESTED

    for args in (["a"], ["-r", "wild"]):
        result = run(*command, *args)
        assert result.exit_code != 0
        assert "in nested workspaces, such as " in result.output


def test_a_list_says_when_only_nested_images_are_left(workspace):
    """The pattern matches the workspace's own files too, none of them an image."""
    for name in PHOTOS:
        (workspace / name).unlink()
    result = run("motion", "-r", "all")
    assert result.exit_code == 1
    assert "are all in nested workspaces, such as a/pin." in result.output


def test_a_list_without_an_image_is_an_error_beside_a_nested_drawing(workspace, chosen):
    """The list's one member is the file of the lists, and the one image file it
    matches is a drawing in the nested workspace."""
    for name in (*PHOTOS, *NESTED):
        (workspace / name).unlink()
    before = sorted(workspace.rglob("*"))
    result = CliRunner().invoke(main, ["match", "--exhaustive", "-r", "all"])
    assert result.exit_code == 1
    assert "members of named image list 'all' is an image file" in result.output
    assert not chosen
    assert sorted(workspace.rglob("*")) == before


def test_ws_mipmaps_leaves_a_nested_workspace_alone(workspace):
    orphans = []
    for root in (workspace, workspace / "a/pin"):
        orphan = root / ".sfm-mipmaps/gone.jpg-mip1-q95-gsRGB.jpg"
        orphan.parent.mkdir()
        orphan.touch()
        orphans.append(orphan)
    result = run("ws", "mipmaps", ".")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("Images: 4,")
    assert lines[1].startswith(LINE)

    # The check lists what a prune of the same paths deletes.
    result = run("ws", "mipmaps", "--check", ".")
    assert LINE in result.output
    assert "--prune would delete: 1" in result.output
    result = run("ws", "mipmaps", "--prune", ".")
    assert result.exit_code == 0, result.output
    assert "Deleted 1 orphan file(s):" in result.output
    lines = result.output.splitlines()
    at = lines.index("Nested workspaces, not searched; name one to prune it:")
    assert Path(lines[at + 1].strip()) == Path("a/pin")
    assert [orphan.exists() for orphan in orphans] == [False, True]
    result = run("ws", "mipmaps", "--prune", ".", "a/pin")
    assert "Nested workspaces" not in result.output
    assert not orphans[1].exists()


def test_camrig_create_takes_the_images_its_pattern_names(workspace):
    create = ["camrig", "create"]
    params = ["--camera-model", "PINHOLE", "--params", "8,8,4,2"]
    # The output is outside `ws`, so the patterns match nothing in the current
    # directory, where Click would expand them on Windows. `ws` is named.
    out = workspace.parent / "r.camrig"
    result = run(*create, "ws/**/*.jpg", out, *params)
    assert result.exit_code == 0, result.output
    assert f"  images:   4\n  {LINE}" in result.output
    out.unlink()

    result = run(*create, "ws/a/*/im/*.jpg", out, *params)
    assert result.exit_code == 1
    assert "all in nested workspaces" in " ".join(result.output.split())
    assert not out.exists()

    result = run(*create, "ws/a/pin/**/f_%d.jpg", out, *params)
    assert result.exit_code == 0, result.output
    assert "  images:   3\n" in result.output
    assert LINE not in result.output


def test_a_pattern_looks_up_each_directory_once(workspace, monkeypatch):
    asked = []
    real = camrig_pattern.nested_workspace_of_match
    monkeypatch.setattr(
        camrig_pattern,
        "nested_workspace_of_match",
        lambda *args: asked.append(args[2]) or real(*args),
    )
    matches, left_out = match_pattern_and_left_out(workspace, "**/f_*.jpg")
    assert matches == [(workspace / name).resolve() for name in PHOTOS]
    assert left_out == LeftOut(0, 3, workspace / "a/pin")
    assert len(asked) == 2


def write_rig(path: str, *patterns: str):
    """A `.camrig` with one sensor per pattern, all with an 8 x 4 camera."""
    keys = ("focal_length_x", "focal_length_y", "principal_point_x")
    parameters = {**dict.fromkeys(keys, 4.0), "principal_point_y": 2.0}
    count = len(patterns)
    write_camrig(
        path=path,
        name="r",
        rig_type="generic",
        cameras=[
            {"model": "PINHOLE", "width": 8, "height": 4, "parameters": parameters}
        ],
        sensor_image_patterns=list(patterns),
        camera_indexes=[0] * count,
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]] * count),
        translations_xyz=np.zeros((count, 3)),
    )


def test_a_camrig_covers_the_nested_images_it_is_given(workspace, capsys):
    """An image of the run, named directly or held by its `.matches` file, takes
    its `.camrig`'s camera, or its sensor and frame, wherever it is."""
    given = [(workspace / name).resolve() for name in (PHOTOS[0], NESTED[1])]
    write_rig("r.camrig", "**/*.jpg")
    assert find_images(workspace, "**/*.jpg", given)[0] == [NESTED[1], *PHOTOS]
    result = resolve_camrig_for_solve(given, workspace, None)
    assert [camera.images for camera in result.cameras] == [set(given)]
    assert "covered by no .camrig" not in capsys.readouterr().out

    # The nested `f_1.jpg` nobody gave would clash with one in `a/other`.
    (workspace / "a/other/im").mkdir(parents=True)
    shutil.copy(PHOTOS[0], "a/other/im/f_1.jpg")
    write_rig("r.camrig", "b/f_%d.jpg", "a/*/im/f_%d.jpg")
    result = resolve_camrig_for_solve(given, workspace, None)
    expected = {given[0]: (0, 1), given[1]: (1, 2)}
    assert [rig.assignments for rig in result.rigs] == [expected]


def test_camrig_cp_searches_the_folders_the_prefixes_name(workspace, photo):
    """A workspace nested below a prefix's folder would be a second sequence."""
    for name in ("b/pin/f_1.jpg", "c/f_1.jpg", "c/f_2.jpg", "c/f_3.jpg"):
        (workspace / name).parent.mkdir(exist_ok=True)
        shutil.copy(photo, workspace / name)
    (workspace / "b/pin/.sfm-workspace.json").write_text('{"version": 2}')
    (workspace / PHOTOS[3]).unlink()
    config = workspace / "rig_config.json"

    def cp(second: str):
        sensors = [
            {"image_prefix": "b/", "ref_sensor": True},
            {"image_prefix": second, "cam_from_rig_rotation": [1, 0, 0, 0]},
        ]
        config.write_text(json.dumps([{"cameras": sensors}]))
        return run("camrig", "cp", config, "r.camrig")

    for second in ("c/", "a/pin/im/"):
        result = cp(second)
        assert result.exit_code == 0, result.output
        assert "2 sensors, 3 frames" in result.output
        assert "  Left out 1 image(s) in nested workspaces" in result.output
        patterns = read_camrig("r.camrig")["sensor_image_patterns"]
        assert patterns == ["b/f_%d.jpg", f"{second}f_%d.jpg"]
        Path("r.camrig").unlink()

    result = cp("a/")
    assert result.exit_code == 1
    assert "whose paths start with 'a/' are all in nested" in result.output


@pytest.mark.parametrize("value, count", [("all", 4), ("all[:3]", 3)])
def test_a_list_keeps_the_same_images_of_a_file_as_on_disk(workspace, value, count):
    """A `.matches` file or a reconstruction made before nested workspaces were
    left out can hold their images."""
    names = [*NESTED, *PHOTOS]
    recon = SimpleNamespace(workspace_dir=workspace, image_names=names)

    def kept(selection, echo):
        image_filter = matches_image_filter(
            selection, "m.matches", extensions=PHOTOGRAPH_EXTENSIONS, echo=echo
        )
        first = image_filter.keep(workspace, names)
        assert reconstruction_list_indices(recon, selection, "r.sfmr", echo) == first
        return [names[i] for i in first]

    lines = []
    assert kept(parse_image_selection((value,)), lines.append) == PHOTOS[:count]
    assert [line.startswith(LINE + "a/pin") for line in lines] == [True] * 2
    assert kept(parse_image_selection(("named",)), lines.append) == NESTED
    assert len(lines) == 2
