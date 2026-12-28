# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The checks of an output path that a command makes before it does any work.

A path below a file is refused: Windows reports such a path as missing, as it
does one that can be made. Files in the way are found however the path to their
directory is written. A command that works before it writes refuses such a path
while it reads its command line.
"""

import os
import stat
from pathlib import Path
from unittest.mock import MagicMock

import click
import pytest
from click.testing import CliRunner

from sfmtool._output_directory import (
    make_picture_directory,
    output_directory_path_problem,
    new_directory_problem,
    output_file_problem,
    require_files_absent,
    require_new_or_empty_directory,
    require_no_rig_output,
)
from sfmtool.colmap.db_output import require_writable_database_path

from sfmtool._commands import compare, pick_images
from sfmtool._commands.flow import flow
from sfmtool.cli import main
from sfmtool.workspace import NOT_PHOTOGRAPHS_MARKER

from .conftest import file_bytes, link_directory

A_FILE = "is a file or a broken link, or is below one"


@pytest.mark.parametrize(
    "path",
    ["held.txt", "held.txt/out", "held.txt/out/deeper", "new/../held.txt/out"],
)
def test_a_path_at_or_below_a_file_is_refused(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("held.txt").write_text("kept")
    path = Path(path)

    assert new_directory_problem(path) == A_FILE
    assert output_directory_path_problem(path) == A_FILE
    assert output_file_problem(path / "x") == "is below a file or a broken link"
    with pytest.raises(ValueError, match=f"{A_FILE}. Nothing was"):
        require_new_or_empty_directory(path, command="sfm x", argument="with -o")
    with pytest.raises(ValueError, match=f"{A_FILE}. Nothing was"):
        require_no_rig_output(path, ["front"], "x.camrig", command="sfm x")
    with pytest.raises(ValueError, match=f"{A_FILE}. Nothing was"):
        require_files_absent(path, ["x"], command="sfm x", argument="with -o")
    with pytest.raises(ValueError, match="is below a file or a broken link. Nothing"):
        require_writable_database_path(path / "x.db")


@pytest.mark.parametrize("path", ["new", "new/deeper", "empty", "empty/new"])
def test_a_directory_that_can_be_made_is_accepted(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("empty").mkdir()

    assert new_directory_problem(Path(path)) is None
    assert output_directory_path_problem(Path(path)) is None
    assert output_file_problem(Path(path) / "x") is None
    require_no_rig_output(Path(path), ["front"], "x.camrig", command="sfm x")
    require_files_absent(Path(path), ["x"], command="sfm x", argument="with -o")
    require_writable_database_path(Path(path) / "x.db")


def test_a_link_to_nothing_is_in_the_way(tmp_path):
    (tmp_path / "target").mkdir()
    link_directory(tmp_path / "target", tmp_path / "x.txt")
    (tmp_path / "target").rmdir()

    with pytest.raises(ValueError, match="already holds x.txt"):
        require_files_absent(tmp_path, ["x.txt"], command="x", argument="with -o")


@pytest.mark.parametrize("below", ["", "deeper"])
def test_a_path_at_or_below_a_link_to_nothing_is_refused(tmp_path, below):
    (tmp_path / "target").mkdir()
    link_directory(tmp_path / "target", tmp_path / "link")
    (tmp_path / "target").rmdir()
    path = tmp_path / "link" / below

    # What the checks foretell.
    with pytest.raises(OSError):
        path.mkdir(parents=True, exist_ok=True)
    assert output_file_problem(path / "x") == "is below a file or a broken link"
    assert output_directory_path_problem(path) == A_FILE
    assert new_directory_problem(path) == A_FILE


@pytest.mark.parametrize("path", ["d", "link", "new/../d"])
def test_a_directory_is_no_output_file(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("d").mkdir()
    link_directory(tmp_path / "d", tmp_path / "link")

    assert output_file_problem(Path(path)) == "is a directory"
    assert output_directory_path_problem(Path(path)) is None


def test_a_name_the_system_refuses_is_no_output_path(tmp_path):
    names = ["x" * 300]
    if os.name == "nt":
        names.append("a*b")
    for name in names:
        # What the checks foretell.
        with pytest.raises(OSError):
            (tmp_path / name).write_text("x")
        for path in (tmp_path / name, tmp_path / "new" / name):
            problem = f"cannot be made: the system refuses the name {name}"
            assert output_file_problem(path) == problem
            assert output_file_problem(path / "x") == problem
            assert output_directory_path_problem(path) == problem


def test_a_file_that_can_be_replaced_is_an_output_file(tmp_path):
    path = tmp_path / "x"
    path.write_text("replaced")
    assert output_file_problem(path) is None

    path.chmod(stat.S_IREAD)
    try:
        # Elsewhere a new file moved to the path replaces a read-only one.
        expected = "is a read-only file" if os.name == "nt" else None
        assert output_file_problem(path) == expected
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.parametrize("target", ["read-only", "missing", "read-only/below"])
def test_a_link_to_no_directory_is_an_output_file(tmp_path, monkeypatch, target):
    """A file moved to the path replaces the link, whatever the link names."""
    monkeypatch.chdir(tmp_path)
    read_only = Path("read-only")
    read_only.write_text("kept")
    try:
        os.symlink(target, "link")
    except OSError as e:
        pytest.skip(f"this system makes no link here: {e}")

    read_only.chmod(stat.S_IREAD)
    try:
        assert output_file_problem(Path("link")) is None
        # What the check foretells.
        Path("new").write_text("new")
        os.replace("new", "link")
        assert Path("link").read_text() == "new"
        assert read_only.read_text() == "kept"
    finally:
        read_only.chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.parametrize("path", ["out", "link", "OUT", "out/../out", "new/../out"])
def test_files_in_the_way_are_found_by_any_path(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("out/b.txt").mkdir(parents=True)
    Path("out/C.txt").write_text("kept")
    link_directory(tmp_path / "out", tmp_path / "link")
    if path == "OUT" and not os.path.exists(path):
        pytest.skip("this file system tells letter case apart")

    with pytest.raises(ValueError, match="already holds b.txt, C.txt. Nothing was"):
        require_files_absent(
            Path(path), ["a.txt", "b.txt", "C.txt"], command="x", argument="with -o"
        )
    assert "holds C.txt, b.txt/" in new_directory_problem(Path(path))
    with pytest.raises(ValueError, match="delete it first") as refused:
        require_new_or_empty_directory(Path(path), command="x", argument="with -o")
    assert f"directory {Path(path)} is not empty" in str(refused.value)
    Path("out/b.txt/x").touch()
    with pytest.raises(ValueError, match=r"already holds b.txt/ \(with x\), C.txt"):
        require_no_rig_output(Path(path), ["b.txt"], "C.txt", command="x")
    Path("out/x.db-wal").touch()
    with pytest.raises(ValueError, match="holds x.db-wal, which SQLite keeps"):
        require_writable_database_path(Path(path) / "x.db")
    if os.path.exists("out/c.txt"):
        with pytest.raises(ValueError, match="already holds c.txt. Nothing was"):
            require_files_absent(Path(path), ["c.txt"], command="x", argument="with -o")


# Each command line with its output path left out, which goes last. The inputs
# are files that hold nothing, so a command that began its work would fail with
# another message.
OUTPUT_FILES = {
    "solve -i": ["solve", "-i", "image.jpg", "-o"],
    "solve -g": ["solve", "-g", "image.jpg", "-o"],
    "solve matches": ["solve", "-i", "in.matches", "-o"],
    "match": ["match", "--exhaustive", "image.jpg", "-o"],
    "match --merge": ["match", "--merge", "in.matches", "in.matches", "-o"],
    "match --derive-pairs": ["match", "--derive-pairs", "in.matches", "-o"],
    "cluster-patches": ["cluster-patches", "-i", "in.matches", "-o"],
    "densify": ["densify", "in.sfmr"],
    "embed-patches": ["embed-patches", "in.sfmr"],
    "xform": ["xform", "--scale", "2", "in.sfmr"],
    "merge": ["merge", "in.sfmr", "in.sfmr", "-o"],
    "from-colmap-bin": ["from-colmap-bin", ".", "--image-dir", ".", "-o"],
    "panorama": ["panorama", "in.sfmr", "-o"],
    "inspect --strips": ["inspect", "in.sfmr", "1", "--strips", "-o"],
    "compare --strips": ["compare", "in.sfmr", "in.sfmr", "--strips"],
    "epipolar --draw": ["epipolar", "in.sfmr", "1", "2", "--draw"],
    "motion --json": ["motion", "in.sfmr", "--json"],
    "pick-images --json": ["pick-images", "image.jpg", "--json"],
    "estimate-intrinsics": ["estimate-intrinsics", "in.matches", "--write-camrig"],
}
# These fill a directory with pictures, which they mark.
PICTURE_DIRECTORIES = {
    "sift --draw": ["sift", "image.jpg", "--draw"],
    "motion": ["motion", "image.jpg", "--save-flow-dir"],
    "heatmap": ["heatmap", "in.sfmr", "-o"],
    "render-patches": ["render-patches", "in.sfmr", "-o"],
}
OUTPUT_DIRECTORIES = {
    "solve": ["solve", "-i", "image.jpg", "--sfmr-dir"],
    "solve --seq-overlap": [
        *["solve", "-i", "image.jpg", "--seq-overlap", "4,2", "--sfmr-dir"]
    ],
    **PICTURE_DIRECTORIES,
}


@pytest.fixture
def empty_inputs(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for name in ("image.jpg", "in.sfmr", "in.matches", "held.txt"):
        Path(name).touch()
    Path("d.sfmr").mkdir()
    return tmp_path


def _refusal(args: list[str], root: Path) -> str:
    """The error of a usage error that leaves the files of ``root`` as they are."""
    before = sorted(root.rglob("*"))
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2, result.output
    assert sorted(root.rglob("*")) == before
    return result.output


@pytest.mark.parametrize("args", OUTPUT_FILES.values(), ids=OUTPUT_FILES)
def test_a_command_refuses_its_output_file_before_any_work(empty_inputs, args):
    output = _refusal([*args, "d.sfmr"], empty_inputs)
    assert "d.sfmr is a directory. Nothing was written." in output
    below = str(Path("held.txt/x.sfmr"))
    output = _refusal([*args, below], empty_inputs)
    assert f"{below} is below a file or a broken link. Nothing was written." in output


FLOW_DRAW = ["flow", "image.jpg", "image.jpg", "--draw"]
OUTPUT_IMAGES = {
    name: OUTPUT_FILES[name]
    for name in ("panorama", "inspect --strips", "compare --strips", "epipolar --draw")
} | {
    "flow --draw": FLOW_DRAW,
    "flow --side-by-side": [*FLOW_DRAW[:-1], "--side-by-side", "--draw"],
}


@pytest.mark.parametrize("args", OUTPUT_IMAGES.values(), ids=OUTPUT_IMAGES)
def test_a_command_refuses_an_image_extension_before_any_work(empty_inputs, args):
    output = " ".join(_refusal([*args, "new/x.xyz"], empty_inputs).split())
    assert "has the extension .xyz, which names no image format" in output
    assert ".jpg" in output and ".png" in output
    assert "Nothing was written." in output
    output = _refusal([*args, "x"], empty_inputs)
    assert "has no extension to name an image format" in output
    # Extensions that are written pass, and the command fails on its inputs.
    for path in ("new/x.PNG", "x.Jpg", "x.jfif", "x.webp"):
        result = CliRunner().invoke(main, [*args, path])
        assert result.exit_code != 0
        assert "Nothing was written" not in result.output


def test_flow_checks_the_images_it_writes(empty_inputs):
    # The path itself is written only with --side-by-side, before or after it.
    Path("d.png").mkdir()
    for args in (["d.png", "--side-by-side"], ["d.png"]):
        result = CliRunner().invoke(main, [*FLOW_DRAW, *args])
        assert ("d.png is a directory" in result.output) == (len(args) == 2)
    Path("d_B.png").mkdir()
    assert "d_B.png is a directory" in _refusal([*FLOW_DRAW, "d.png"], empty_inputs)
    below = str(Path("held.txt/x.png"))
    output = _refusal([*FLOW_DRAW, below], empty_inputs)
    assert "x_flow.png is below a file or a broken link. Nothing was" in output


def test_an_empty_image_path_draws_nothing(empty_inputs):
    output = _refusal([*OUTPUT_FILES["panorama"], ""], empty_inputs)
    assert "--output is empty" in output
    ctx = click.Context(flow, info_name="flow")
    flow.parse_args(ctx, ["image.jpg", "image.jpg", "--draw", ""])
    assert ctx.params["output_path"] is None


def test_an_empty_path_of_an_extra_output_means_no_output(empty_inputs, monkeypatch):
    given = {}
    monkeypatch.setattr(compare, "SfmrReconstruction", MagicMock())
    monkeypatch.setattr(
        compare, "compare_reconstructions", lambda *_, **kwargs: given.update(kwargs)
    )
    monkeypatch.setattr(pick_images, "_run", lambda **kwargs: given.update(kwargs))
    Path(".sfm-workspace.json").write_text("{}")
    for name, option in (
        ("compare --strips", "strips_out"),
        ("pick-images --json", "json_path"),
    ):
        result = CliRunner().invoke(main, [*OUTPUT_FILES[name], ""])
        assert result.exit_code == 0, result.output
        assert given[option] is None


def test_epipolar_takes_an_empty_draw_path_as_none_given(empty_inputs):
    args = ["epipolar", "in.sfmr", "--draw", ""]
    assert "Must specify either" in _refusal(args, empty_inputs)
    result = CliRunner().invoke(main, [*args, "--pairs-dir", "pairs"])
    # It fails on the empty reconstruction, not for having two modes.
    assert result.exit_code == 1, result.output
    assert "mutually exclusive" not in result.output


@pytest.mark.parametrize("args", OUTPUT_DIRECTORIES.values(), ids=OUTPUT_DIRECTORIES)
def test_a_command_refuses_its_output_directory_before_any_work(empty_inputs, args):
    for path in ("held.txt", str(Path("held.txt/new"))):
        output = _refusal([*args, path], empty_inputs)
        assert f"{path} {A_FILE}. Nothing was written." in output


@pytest.mark.parametrize("args", PICTURE_DIRECTORIES.values(), ids=PICTURE_DIRECTORIES)
def test_a_command_marks_no_directory_that_holds_other_files(empty_inputs, args):
    """The mark would hide the photographs there from later searches."""
    Path("shots").mkdir()
    Path("shots/f_1.jpg").touch()
    output = _refusal([*args, "shots"], empty_inputs)
    assert f"holds f_1.jpg, and no {NOT_PHOTOGRAPHS_MARKER}. That file" in output
    assert "photograph, put an empty file of that name in it. Nothing was" in output
    # With the file it names, the command goes on, to fail on its empty input.
    Path("shots", NOT_PHOTOGRAPHS_MARKER).touch()
    result = CliRunner().invoke(main, [*args, "shots"])
    assert result.exit_code != 0
    assert "Nothing was written" not in result.output


def test_a_picture_directory_is_marked_once(tmp_path):
    """A new and an empty one; a marker already there keeps its text, and other
    files are refused with nothing written."""
    (tmp_path / "empty").mkdir()
    for name in ("new/deeper", "empty"):
        make_picture_directory(tmp_path / name)
        text = (tmp_path / name / NOT_PHOTOGRAPHS_MARKER).read_text()
        assert "are not photographs" in text
        (tmp_path / name / NOT_PHOTOGRAPHS_MARKER).write_text("mine")
        (tmp_path / name / "f_1.png").touch()
        make_picture_directory(tmp_path / name)
        assert file_bytes(tmp_path / name)[NOT_PHOTOGRAPHS_MARKER] == b"mine"
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots/f_1.png").touch()
    with pytest.raises(ValueError, match="holds f_1.png, and no .*Nothing was"):
        make_picture_directory(tmp_path / "shots")
    assert set(file_bytes(tmp_path / "shots")) == {"f_1.png"}


@pytest.mark.parametrize("args", OUTPUT_FILES.values(), ids=OUTPUT_FILES)
def test_an_empty_output_path_is_left_to_the_command(empty_inputs, args):
    result = CliRunner().invoke(main, [*args, ""])
    # Each fails, since its inputs hold nothing, but not for the path's sake.
    assert result.exit_code != 0
    assert "Nothing was written" not in result.output


def test_solve_does_not_check_an_sfmr_dir_it_leaves_unused(empty_inputs):
    args = ["solve", "-i", "in.matches", "--sfmr-dir", "held.txt", "-o"]
    result = CliRunner().invoke(main, [*args, "x.sfmr"])
    assert result.exit_code == 1, result.output
    assert "Nothing was written" not in result.output
    # An empty path is no output path, so the directory is used.
    output = _refusal([*args, ""], empty_inputs)
    assert f"held.txt {A_FILE}. Nothing was written." in output


def test_xform_refuses_its_report_path_before_any_work(empty_inputs):
    args = ["xform", "in.sfmr", "out.sfmr", "--fill-surface-gaps", "report=d.sfmr"]
    assert "report d.sfmr is a directory. Nothing was" in _refusal(args, empty_inputs)
