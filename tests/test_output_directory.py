# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""An output path below a file is refused before a command does any work.

Windows reports such a path as missing, as it does one that can be made.
"""

from pathlib import Path

import pytest

from sfmtool._output_directory import (
    output_directory_problem,
    require_new_or_empty_directory,
    require_no_rig_output,
)
from sfmtool.colmap.db_output import require_writable_database_path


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
    with pytest.raises(ValueError, match="is below a file. Nothing was written"):
        require_writable_database_path(path / "x.db")


@pytest.mark.parametrize("path", ["new", "new/deeper", "empty", "empty/new"])
def test_a_directory_that_can_be_made_is_accepted(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    Path("empty").mkdir()

    assert output_directory_problem(Path(path)) is None
    require_no_rig_output(Path(path), ["front"], "x.camrig", command="sfm x")
    require_writable_database_path(Path(path) / "x.db")
