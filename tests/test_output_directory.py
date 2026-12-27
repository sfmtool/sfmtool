# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The checks of an output path that a command makes before it does any work.

A path below a file is refused: Windows reports such a path as missing, as it
does one that can be made. Files in the way are found however the path to their
directory is written.
"""

import os
from pathlib import Path

import pytest

from sfmtool._output_directory import (
    output_directory_problem,
    require_files_absent,
    require_new_or_empty_directory,
    require_no_rig_output,
)
from sfmtool.colmap.db_output import require_writable_database_path

from .conftest import link_directory


@pytest.mark.parametrize("below", ["", "out", "out/deeper"])
def test_a_path_at_or_below_a_file_is_refused(tmp_path, monkeypatch, below):
    monkeypatch.chdir(tmp_path)
    Path("held.txt").write_text("kept")
    path = Path("held.txt") / below

    assert output_directory_problem(path) == "is a file, or is below one"
    with pytest.raises(ValueError, match="is a file, or is below one. Nothing was"):
        require_new_or_empty_directory(path, command="sfm x", argument="with -o")
    with pytest.raises(ValueError, match="is a file, or is below one. Nothing was"):
        require_no_rig_output(path, ["front"], "x.camrig", command="sfm x")
    with pytest.raises(ValueError, match="is a file, or is below one. Nothing was"):
        require_files_absent(path, ["x"], command="sfm x", argument="with -o")
    with pytest.raises(ValueError, match="is below a file. Nothing was written"):
        require_writable_database_path(path / "x.db")


@pytest.mark.parametrize("path", ["new", "new/deeper", "empty", "empty/new"])
def test_a_directory_that_can_be_made_is_accepted(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("empty").mkdir()

    assert output_directory_problem(Path(path)) is None
    require_no_rig_output(Path(path), ["front"], "x.camrig", command="sfm x")
    require_files_absent(Path(path), ["x"], command="sfm x", argument="with -o")
    require_writable_database_path(Path(path) / "x.db")


def test_a_link_to_nothing_is_in_the_way(tmp_path):
    (tmp_path / "target").mkdir()
    link_directory(tmp_path / "target", tmp_path / "x.txt")
    (tmp_path / "target").rmdir()

    with pytest.raises(ValueError, match="already holds x.txt"):
        require_files_absent(tmp_path, ["x.txt"], command="x", argument="with -o")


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
    if os.path.exists("out/c.txt"):
        with pytest.raises(ValueError, match="already holds c.txt. Nothing was"):
            require_files_absent(Path(path), ["c.txt"], command="x", argument="with -o")
