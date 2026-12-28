# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The searches and patterns that choose images leave out the ones of a nested
workspace, such as the output of `sfm undistort`, and of a directory marked
`.sfm-not-photographs`, such as the output of `sfm heatmap`, print how many, and
use them when the directory, the file or a pattern names them.

The rule for a directory is tested in `sfmtool_core::workspace::search_boundary`
and that for a named image list in `sfmtool_core::workspace::named_image_lists`.
The commands that mark a directory are tested in `test_output_directory.py`.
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
import sfmtool.camrig.pattern as camrig_pattern
from sfmtool import _filenames
from sfmtool._commands._range_options import (
    matches_image_filter,
    parse_image_selection,
    reconstruction_list_indices,
)
from sfmtool._filenames import FoundFiles, LeftOut, find_files
from sfmtool._pick_images import find_rigs
from sfmtool.camrig.create import find_images
from sfmtool.camrig.pattern import match_pattern_and_left_out
from sfmtool.camrig.resolver import resolve_camrig_for_solve
from sfmtool.cli import main
from sfmtool.fileio import read_camrig, write_camrig
from sfmtool.workspace import (
    NAMED_IMAGE_LISTS_FILE_NAME,
    NOT_PHOTOGRAPHS_MARKER,
    PHOTOGRAPH_EXTENSIONS,
    write_sfmtool_workspace_marker,
)

PHOTOS = [f"b/f_{i}.jpg" for i in (1, 2, 3, 4)]
# Sorted before the photographs, so a slice that counted them would differ.
NESTED = [f"a/pin/im/f_{i}.jpg" for i in (1, 2, 3)]
MARKED = [f"a/viz/f_{i}.jpg" for i in (1, 2)]
WORKSPACE, PICTURES = "a nested workspace", "marked .sfm-not-photographs"
BOTH = f"3 in a/pin ({WORKSPACE}), 2 in a/viz ({PICTURES})"
LINE = f"Left out 5 image(s): {BOTH}. To use a directory's images, name it.\n"


@pytest.fixture(scope="module")
def photo(tmp_path_factory) -> Path:
    """An 8 x 4 image, which every image file of these tests is a copy of."""
    path = tmp_path_factory.mktemp("photo") / "p.jpg"
    assert cv2.imwrite(str(path), np.zeros((4, 8, 3), np.uint8))
    return path


@pytest.fixture
def workspace(tmp_path, photo, monkeypatch) -> Path:
    """The workspace `ws`, the current directory, with the workspace `a/pin`
    nested in it and the marked directory `a/viz`, and lists that reach
    everything, only those two by a wildcard, and each of them by its name."""
    root = tmp_path / "ws"
    for name in (*PHOTOS, *NESTED, *MARKED):
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(photo, root / name)
    for directory in (root, root / "a/pin"):
        write_sfmtool_workspace_marker(directory)
    (root / "a/viz" / NOT_PHOTOGRAPHS_MARKER).touch()
    lists = {
        "all": "**/*",
        "wild": "a/**/*.jpg",
        "pin": "a/pin/*/f_%d.jpg",
        "viz": "a/viz/f_%d.jpg",
    }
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


def run(*args) -> tuple[int, str]:
    """The exit code and the output, with every path's separator a `/`."""
    result = CliRunner().invoke(main, [str(a) for a in args])
    return result.exit_code, result.output.replace("\\", "/")


def test_a_search_takes_a_directory_s_images_only_when_it_is_named(
    workspace, monkeypatch
):
    asked = []
    real = _filenames.search_boundary_of
    monkeypatch.setattr(
        _filenames,
        "search_boundary_of",
        lambda directory, searched: (
            asked.append(directory) or real(directory, searched)
        ),
    )
    kinds = {"extensions": PHOTOGRAPH_EXTENSIONS}
    photos = [workspace / name for name in PHOTOS]
    nested = [workspace / name for name in NESTED]
    marked = [workspace / name for name in MARKED]
    pin, viz = workspace / "a/pin", workspace / "a/viz"

    def left_out(pin_count, viz_count, root=workspace):
        counts = {
            (root / "a/pin", WORKSPACE): pin_count,
            (root / "a/viz", PICTURES): viz_count,
        }
        return LeftOut({key: n for key, n in counts.items() if n})

    def found(*paths, **kwargs):
        result = find_files(paths, **kinds, **kwargs)
        return FoundFiles(sorted(result.paths), result.left_out)

    assert found(workspace) == FoundFiles(photos, left_out(3, 2))
    # Each directory is looked up once, not each file.
    assert sorted(asked) == [workspace / "a/pin/im", viz, workspace / "b"]
    # Below a directory in no workspace, and one that is no workspace's root.
    above = found(workspace.parent)
    expected = left_out(3, 2) + LeftOut({(workspace, WORKSPACE): 4})
    assert (above.paths, above.left_out) == ([], expected)
    assert found(workspace / "a") == FoundFiles([], left_out(3, 2))
    assert found(Path("a")) == FoundFiles([], left_out(3, 2, Path()))
    # Named itself, or a directory in it, before or after the outer one.
    assert found(pin) == found(pin / "im") == FoundFiles(nested)
    assert found(viz) == FoundFiles(marked)
    for paths in ([workspace, pin], [pin, workspace]):
        assert found(*paths) == FoundFiles(sorted(photos + nested), left_out(0, 2))
    # A file named itself is taken, and the filters come before the count.
    one = found(workspace, nested[0], marked[0])
    expected = sorted([*photos, nested[0], marked[0]])
    assert one == FoundFiles(expected, left_out(2, 1))
    assert found(workspace, numbers=[3]).left_out == left_out(1, 0)
    # Below the marked directory too, whatever its own subdirectories hold.
    (viz / "walk1").mkdir()
    marked[0].rename(viz / "walk1/f_1.jpg")
    assert found(workspace).left_out == left_out(3, 2)


def test_the_message_names_the_three_directories_with_the_most_images():
    counts = {(name, PICTURES): n for name, n in zip("abcde", (1, 2, 5, 1, 3))}
    listed = ", ".join(f"{n} in {d} ({PICTURES})" for d, n in ("c5", "e3", "b2"))
    assert LeftOut(counts).line() == (
        f"Left out 12 image(s): {listed}, 2 in 2 more. To use a directory's "
        "images, name it."
    )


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
        code, output = run(*command, *args)
        assert code == 0, output
        assert names() == expected
        assert output.count(LINE) == 1, output
    for args, expected in (
        (["a/pin"], NESTED),
        (NESTED, NESTED),
        (["-r", "pin"], NESTED),
        # `motion` needs three images, so the marked ones come with others.
        (["b", "a/viz"], [*MARKED, *PHOTOS]),
        (["b", MARKED[0]], [MARKED[0], *PHOTOS]),
    ):
        code, output = run(*command, *args)
        assert code == 0, output
        if command == ["motion"]:
            expected = [name for name in expected if name not in MARKED]
        assert names() == expected
        assert "Left out" not in output

    code, output = run(*command, "a")
    assert code != 0
    assert f"directories are left out: {BOTH}." in output
    code, output = run(*command, "-r", "wild")
    assert code != 0
    assert "'wild' matches 5 file(s), all left out" in output


def test_motion_prints_the_count_when_it_finds_no_sequence(workspace):
    code, output = run("motion", "-r", "all[:2]")
    assert code == 1
    assert "No numbered sequences detected" in output
    assert LINE in output


def test_a_list_says_when_the_images_left_out_are_all_it_has(workspace):
    """The pattern matches the workspace's own files too, none of them an image."""
    for name in PHOTOS:
        (workspace / name).unlink()
    code, output = run("motion", "-r", "all")
    assert code == 1
    assert f"named image list 'all' are left out: {BOTH}." in output


def test_pick_images_takes_the_photographs(workspace, monkeypatch):
    """The count is printed under the sequences; the walk's set-up, which comes
    next, is stopped."""
    grouped = []

    def stop(sequences, *_args):
        grouped.extend(sequences)
        raise pick_images_command.click.ClickException("stopped")

    monkeypatch.setattr("sfmtool._pick_images.capture_sequences", stop)
    for args, count in ((["."], 4), (["-r", "all[:3]"], 3)):
        grouped.clear()
        _code, output = run("pick-images", *args)
        assert "Error: stopped" in output
        assert [(s.name, len(s.numbers)) for s in grouped] == [("b/f_%d.jpg", count)]
        assert output.count(LINE) == 1


def test_pano2rig_reads_a_marked_directory_it_is_given(workspace):
    code, output = run("pano2rig", "a/viz", "-o", "faces", "--face-size", "2")
    assert code == 0, output
    assert "from 2 panoramas" in output


def test_ws_mipmaps_leaves_a_nested_workspace_alone(workspace):
    orphans = []
    for root in (workspace, workspace / "a/pin"):
        orphan = root / ".sfm-mipmaps/gone.jpg-mip1-q95-gsRGB.jpg"
        orphan.parent.mkdir()
        orphan.touch()
        orphans.append(orphan)
    code, output = run("ws", "mipmaps", ".")
    assert code == 0, output
    first, second = output.splitlines(keepends=True)[:2]
    assert first.startswith("Images: 4,")
    assert second == LINE

    # The check lists what a prune of the same paths deletes.
    _code, output = run("ws", "mipmaps", "--check", ".")
    assert LINE in output
    assert "--prune would delete: 1" in output
    code, output = run("ws", "mipmaps", "--prune", ".")
    assert code == 0, output
    assert "Deleted 1 orphan file(s):" in output
    lines = output.splitlines()
    at = lines.index("Nested workspaces, not searched; name one to prune it:")
    assert lines[at + 1].strip() == "a/pin"
    assert [orphan.exists() for orphan in orphans] == [False, True]
    _code, output = run("ws", "mipmaps", "--prune", ".", "a/pin")
    assert "Nested workspaces" not in output
    assert not orphans[1].exists()


def test_camrig_create_takes_the_images_its_pattern_names(workspace):
    create = ["camrig", "create"]
    params = ["--camera-model", "PINHOLE", "--params", "8,8,4,2"]
    # The output is outside `ws`, so the patterns match nothing in the current
    # directory, where Click would expand them on Windows. `ws` is named.
    out = workspace.parent / "r.camrig"
    code, output = run(*create, "ws/**/*.jpg", out, *params)
    assert code == 0, output
    assert "  images:   4\n  Left out 5 image(s): 3 in " in output
    assert f"ws/a/viz ({PICTURES}). To use" in output
    out.unlink()

    code, output = run(*create, "ws/a/*/im/*.jpg", out, *params)
    assert code == 1
    assert "are left out: 3 in " in output
    assert not out.exists()

    for pattern, count in (("ws/a/pin/**/f_%d.jpg", 3), ("ws/a/viz/f_%d.jpg", 2)):
        code, output = run(*create, pattern, out, *params)
        assert code == 0, output
        assert f"  images:   {count}\n" in output
        assert "Left out" not in output
        out.unlink()


def test_a_pattern_looks_up_each_directory_once(workspace, monkeypatch):
    asked = []
    real = camrig_pattern.search_boundary_of_match
    monkeypatch.setattr(
        camrig_pattern,
        "search_boundary_of_match",
        lambda *args: asked.append(args[2]) or real(*args),
    )
    matches, left_out = match_pattern_and_left_out(workspace, "**/f_*.jpg")
    assert matches == [(workspace / name).resolve() for name in PHOTOS]
    pin, viz = workspace / "a/pin", workspace / "a/viz"
    assert left_out == LeftOut({(pin, WORKSPACE): 3, (viz, PICTURES): 2})
    assert len(asked) == 3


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


def test_a_camrig_covers_the_images_it_is_given(workspace, capsys):
    """An image of the run, named directly or held by its `.matches` file, takes
    its `.camrig`'s camera, or its sensor and frame, wherever it is."""
    names = [NESTED[1], MARKED[0], PHOTOS[0]]
    given = [(workspace / name).resolve() for name in names]
    write_rig("r.camrig", "**/*.jpg")
    assert find_images(workspace, "**/*.jpg", given)[0] == [*names[:2], *PHOTOS]
    result = resolve_camrig_for_solve(given, workspace, None)
    assert [camera.images for camera in result.cameras] == [set(given)]
    assert "covered by no .camrig" not in capsys.readouterr().out

    # The nested `f_1.jpg` nobody gave would clash with one in `a/other`.
    (workspace / "a/other/im").mkdir(parents=True)
    shutil.copy(PHOTOS[0], "a/other/im/f_1.jpg")
    write_rig("r.camrig", "b/f_%d.jpg", "a/*/im/f_%d.jpg")
    del given[1]
    result = resolve_camrig_for_solve(given, workspace, None)
    expected = {given[0]: (1, 2), given[1]: (0, 1)}
    assert [rig.assignments for rig in result.rigs] == [expected]
    rigs, _cameras, _notes = find_rigs(given, workspace)
    assert [rig.assignments for rig in rigs] == [expected]


def test_camrig_cp_searches_the_folders_the_prefixes_name(workspace, photo):
    """A workspace or a marked directory below a prefix's folder would be a
    second sequence."""
    for name in (
        "b/pin/f_1.jpg",
        "b/viz/f_1.jpg",
        "c/f_1.jpg",
        "c/f_2.jpg",
        "c/f_3.jpg",
    ):
        (workspace / name).parent.mkdir(exist_ok=True)
        shutil.copy(photo, workspace / name)
    (workspace / "b/pin/.sfm-workspace.json").write_text('{"version": 2}')
    (workspace / "b/viz" / NOT_PHOTOGRAPHS_MARKER).touch()
    (workspace / PHOTOS[3]).unlink()
    config = workspace / "rig_config.json"

    def cp(second: str):
        sensors = [
            {"image_prefix": "b/", "ref_sensor": True},
            {"image_prefix": second, "cam_from_rig_rotation": [1, 0, 0, 0]},
        ]
        config.write_text(json.dumps([{"cameras": sensors}]))
        return run("camrig", "cp", config, "r.camrig")

    # It covers the images of the nested workspace that the rig takes.
    write_rig("a/other.camrig", "**/*.jpg")
    for second in ("c/", "a/pin/im/"):
        code, output = cp(second)
        assert code == 0, output
        covers = "a/other.camrig already covers some of these images" in output
        assert covers == (second == "a/pin/im/")
        assert "2 sensors, 3 frames" in output
        assert "  Left out 2 image(s): 1 in " in output
        assert f"b/pin ({WORKSPACE}), 1 in " in output
        assert f"b/viz ({PICTURES}). To use" in output
        patterns = read_camrig("r.camrig")["sensor_image_patterns"]
        assert patterns == ["b/f_%d.jpg", f"{second}f_%d.jpg"]
        Path("r.camrig").unlink()

    code, output = cp("a/")
    assert code == 1
    assert "whose paths start with 'a/' are left out: 3 in " in output


@pytest.mark.parametrize("value, count", [("all", 4), ("all[:3]", 3)])
def test_a_list_keeps_the_same_images_of_a_file_as_on_disk(workspace, value, count):
    """A `.matches` file or a reconstruction can hold images that a list leaves
    out, such as ones that were named directly."""
    names = [*NESTED, *MARKED, *PHOTOS]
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
    assert lines == [LINE.strip()] * 2
    assert kept(parse_image_selection(("pin",)), lines.append) == NESTED
    assert kept(parse_image_selection(("viz",)), lines.append) == MARKED
    assert len(lines) == 2
