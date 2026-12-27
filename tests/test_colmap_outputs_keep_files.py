# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfm to-colmap-db` and `sfm solve --colmap-dir` keep the files that are there.

`sfm to-colmap-db` changes no file but the output it is given, and
`sfm solve --colmap-dir` writes only to a new or empty directory. The solves
here stop at the mapper, which is replaced, so nothing is solved.
"""

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pycolmap
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.reconstruction import SfmrReconstruction

from .conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

IMAGE_COUNT = 3
SQLITE_SUFFIXES = ("-wal", "-shm", "-journal")


def _invoke(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


def _message(result) -> str:
    """The output on one line, since Click may wrap it."""
    return " ".join(result.output.split())


def _files(directory: Path) -> dict[str, bytes | None]:
    """Every file below `directory` with its bytes, and every directory."""
    return {
        p.relative_to(directory).as_posix(): None if p.is_dir() else p.read_bytes()
        for p in directory.rglob("*")
    }


def _db_image_count(db_path: Path) -> int:
    connection = sqlite3.connect(db_path)
    try:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        return connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    finally:
        connection.close()


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> dict[str, Path]:
    """A `.sfmr` and a `.matches` file of three images, in a workspace that
    holds their `.sift` files. Read it; do not modify it."""
    workspace = tmp_path_factory.mktemp("colmap_outputs")
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", workspace)
    truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    recon = truth.subset_by_image_indices(
        np.arange(IMAGE_COUNT, dtype=np.uint32), drop_orphaned_points=True
    )
    for name in recon.image_names:
        shutil.copy(SEOUL_BULL_DIR / name, workspace / name)
    sfmr = workspace / "three.sfmr"
    recon.save(sfmr)
    matches = workspace / "three.matches"
    result = _invoke("match", "--exhaustive", "--output", matches, workspace)
    assert result.exit_code == 0, result.output
    return {"sfmr": sfmr, "matches": matches}


@pytest.fixture(params=["sfmr", "matches"])
def source(request, inputs) -> Path:
    return inputs[request.param]


# --- sfm to-colmap-db ------------------------------------------------------


@pytest.fixture
def broken_off(monkeypatch):
    """Make either mode raise the given exception with its database part
    written."""

    def install(error: BaseException):
        def write_part(path, *_args, **_kwargs):
            # From a .matches file the database already holds the features.
            if not Path(path).exists():
                Path(path).write_bytes(b"part of a database")
            raise error

        monkeypatch.setattr("sfmtool.colmap.db_export.write_colmap_db", write_part)
        monkeypatch.setattr("sfmtool.colmap.db_setup._write_matches_to_db", write_part)

    return install


def test_to_colmap_db_changes_only_its_output(source, tmp_path):
    """Another `database.db`, with SQLite's files of it, stays as it is, and a
    database at the output is replaced."""
    for name in ["database.db", *(f"database.db{s}" for s in SQLITE_SUFFIXES)]:
        (tmp_path / name).write_bytes(f"the user's {name}".encode())
    before = _files(tmp_path)
    (tmp_path / "other.db").write_bytes(b"an earlier database")

    result = _invoke("to-colmap-db", source, tmp_path / "other.db")
    assert result.exit_code == 0, result.output
    assert _db_image_count(tmp_path / "other.db") == IMAGE_COUNT
    after = _files(tmp_path)
    del after["other.db"]
    assert after == before


@pytest.mark.parametrize("error", [RuntimeError("no space"), KeyboardInterrupt()])
def test_to_colmap_db_broken_off_changes_nothing(source, tmp_path, broken_off, error):
    (tmp_path / "database.db").write_bytes(b"an earlier database")
    before = _files(tmp_path)
    broken_off(error)
    for output in ("database.db", "new.db", "new/directory/new.db"):
        result = _invoke("to-colmap-db", source, tmp_path / output)
        assert result.exit_code == 1, result.output
        assert _files(tmp_path) == before, output


@pytest.mark.parametrize("suffix", SQLITE_SUFFIXES)
def test_to_colmap_db_refuses_an_output_sqlite_keeps_a_file_beside(
    source, tmp_path, suffix
):
    (tmp_path / "out.db").write_bytes(b"an earlier database")
    (tmp_path / f"out.db{suffix}").write_bytes(b"its changes")
    before = _files(tmp_path)
    result = _invoke("to-colmap-db", source, tmp_path / "out.db")
    assert result.exit_code == 1, result.output
    assert f"holds out.db{suffix}, which SQLite keeps" in _message(result)
    # Refused before any work.
    assert "Loading matches" not in result.output
    assert "Creating COLMAP database" not in result.output
    assert _files(tmp_path) == before


def test_to_colmap_db_refuses_a_directory(source, tmp_path):
    (tmp_path / "colmap").mkdir()
    result = _invoke("to-colmap-db", source, tmp_path / "colmap")
    assert result.exit_code == 1, result.output
    assert "is a directory. Nothing was written." in _message(result)
    assert _files(tmp_path) == {"colmap": None}


def test_to_colmap_db_makes_the_directories_of_its_output(source, tmp_path):
    output = tmp_path / "new" / "directory" / "out.db"
    result = _invoke("to-colmap-db", source, output)
    assert result.exit_code == 0, result.output
    assert _db_image_count(output) == IMAGE_COUNT
    assert sorted(_files(tmp_path)) == ["new", "new/directory", "new/directory/out.db"]


def test_to_colmap_db_says_when_its_output_cannot_be_replaced(
    source, tmp_path, monkeypatch
):
    """As on Windows, where a file that another program has open cannot be."""
    (tmp_path / "out.db").write_bytes(b"an earlier database")
    before = _files(tmp_path)

    def refuse(*_args):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("sfmtool.colmap.db_output.os.replace", refuse)
    result = _invoke("to-colmap-db", source, tmp_path / "out.db")
    assert result.exit_code == 1, result.output
    assert "out.db: Access is denied. A database already there is unchanged" in (
        _message(result)
    )
    assert _files(tmp_path) == before


# --- sfm solve --colmap-dir ------------------------------------------------


@pytest.fixture
def mapper_dirs(monkeypatch) -> list[Path]:
    """Replace both mappers by one that writes a model file and finds no
    model, and record the directory each solve worked in."""
    directories = []

    def mapper(database_path, _image_path, output_path, _options=None):
        assert Path(database_path).name == "database.db"
        assert _db_image_count(Path(database_path)) == IMAGE_COUNT
        (Path(output_path) / "cameras.bin").write_bytes(b"model")
        directories.append(Path(database_path).parent)
        return {}

    monkeypatch.setattr(pycolmap, "incremental_mapping", mapper)
    monkeypatch.setattr(pycolmap, "global_mapping", mapper)
    return directories


@pytest.mark.parametrize("mode", ["-i", "-g"])
@pytest.mark.parametrize("held", ["database.db", "reconstruction/0/cameras.bin"])
def test_solve_refuses_a_colmap_dir_that_holds_a_file(
    inputs, tmp_path, mapper_dirs, mode, held
):
    """From images, from a `.matches` file and with `--seq-overlap`, before
    any feature is extracted."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", workspace)
    for image in inputs["sfmr"].parent.glob("*.jpg"):
        shutil.copy(image, workspace)
    file = workspace / "colmap" / held
    file.parent.mkdir(parents=True)
    file.write_bytes(b"the user's file")
    before = _files(workspace)
    for args in (
        [workspace],
        [inputs["matches"]],
        [workspace, "--seq-overlap", "3,1"],
    ):
        result = _invoke("solve", mode, "--colmap-dir", workspace / "colmap", *args)
        assert result.exit_code == 1, result.output
        message = _message(result)
        assert "colmap is not empty: it holds" in message
        assert "Give another directory with --colmap-dir" in message
        assert _files(workspace) == before, args
    assert mapper_dirs == []


def test_solve_keeps_its_files_in_a_new_or_empty_colmap_dir_once(
    inputs, tmp_path, mapper_dirs
):
    colmap_dir = tmp_path / "colmap"
    colmap_dir.mkdir()
    for directory in (colmap_dir, tmp_path / "new" / "colmap"):
        solve = ("solve", "-g", "--colmap-dir", directory, inputs["matches"])
        assert "Global mapping failed" in _invoke(*solve).output
        written = _files(directory)
        assert {"database.db", "reconstruction/cameras.bin"} <= set(written)

        assert "is not empty: it holds database.db" in _message(_invoke(*solve))
        assert _files(directory) == written
    assert mapper_dirs == [colmap_dir, tmp_path / "new" / "colmap"]


def test_solve_without_a_colmap_dir_can_be_repeated(inputs, mapper_dirs):
    for _ in range(2):
        result = _invoke("solve", "-g", inputs["matches"])
        assert "Global mapping failed" in result.output
    first, second = mapper_dirs
    assert first != second
    assert not first.exists() and not second.exists()


def test_seq_overlap_gives_each_window_a_directory(inputs, tmp_path, monkeypatch):
    directories = []

    def record(_paths, _workspace_dir, colmap_dir, *_args, **_kwargs):
        assert colmap_dir.is_dir()
        directories.append(colmap_dir)

    monkeypatch.setattr("sfmtool._solve_driver._run_sfm", record)
    colmap_dir = tmp_path / "colmap"
    result = _invoke(
        *("solve", "-g", "--seq-overlap", "2,1"),
        *("--colmap-dir", colmap_dir, inputs["matches"].parent),
    )
    assert result.exit_code == 0, result.output
    assert directories == [colmap_dir / "solve_001", colmap_dir / "solve_002"]
