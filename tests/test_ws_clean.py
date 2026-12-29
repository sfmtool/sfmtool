# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm ws clean``: the SIFT index and cluster patches that Resect Image built
stay while their reconstruction is in the workspace and go when it is not, with
the output and exit status of each run."""

import json
import re
import shutil
import zipfile
from compression import zstd
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool import ops
from sfmtool.cli import main
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.sift.file import get_sift_path_from_recon
from sfmtool.workspace import clean_workspace
from tests.conftest import SEOUL_BULL_DIR

SOLVE = "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr"
# Enough images for a resection, and few to extract features from.
IMAGES = 6
UNUSED = "0123456789abcdef0123456789abcdef"


def _run(*args):
    return CliRunner().invoke(main, ["ws", "clean", *map(str, args)])


@pytest.fixture
def workspace(tmp_path):
    """A workspace with one SIFT index and one cluster-patches file that nothing
    uses, a few bytes each."""
    (tmp_path / ".sfm-workspace.json").write_text(json.dumps({"version": 2}))
    for name in (
        f".sfm-sift-indexes/{UNUSED}.kdf",
        f".sfm-cluster-patches/{UNUSED}.matches",
    ):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_bytes(b"an entry")
    return tmp_path


def _entries(workspace):
    return sorted(
        p.relative_to(workspace).as_posix()
        for name in (".sfm-sift-indexes", ".sfm-cluster-patches")
        for p in (workspace / name).glob("*.*")
        if p.name != "CACHEDIR.TAG"
    )


def test_the_files_a_run_built_stay_while_their_reconstruction_does(tmp_path):
    shutil.copy(SEOUL_BULL_DIR / SOLVE, tmp_path)
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    recon = SfmrReconstruction.load(str(tmp_path / SOLVE))
    recon = recon.subset_by_image_indices(np.arange(IMAGES, dtype=np.uint32), True)
    for name in recon.image_names:
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    # The image names are those of the build, and the poses and points are not.
    (tmp_path / SOLVE).unlink()
    recon.save(tmp_path / "six_images.sfmr")
    ops.resect_image(EditedReconstruction(recon), image_index=2)
    built = _entries(tmp_path)
    assert [name.rsplit(".", 1)[1] for name in built] == ["matches", "kdf"]

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert _entries(tmp_path) == built
    assert "Nothing to delete.\nKept:\n" in result.output
    assert "  SIFT indexes: 1 file(s)\n  Cluster patches: 1 file(s)\n" in result.output

    (tmp_path / "six_images.sfmr").unlink()
    planned = _run(tmp_path, "--dry-run")
    assert planned.exit_code == 0, planned.output
    assert _entries(tmp_path) == built
    assert planned.output.startswith("Dry run: nothing was deleted.\nWorkspace tree: ")
    assert "Would delete 2 file(s):\n" in planned.output

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert _entries(tmp_path) == []
    assert "Deleted 2 file(s):\n" in result.output
    for name in built:
        line = f"  {name}: no .sfmr file in the tree uses it\n"
        assert line in planned.output
        assert line in result.output
    assert (tmp_path / ".sfm-sift-indexes" / "CACHEDIR.TAG").is_file()


def test_a_nested_workspace_is_cleaned_from_the_current_directory(
    workspace, monkeypatch
):
    nested = workspace / "undistorted"
    nested.mkdir()
    (nested / ".sfm-workspace.json").write_text(json.dumps({"version": 2}))
    orphan = nested / ".sfm-mipmaps" / "gone.jpg-mip1-q95-gsRGB.jpg"
    orphan.parent.mkdir()
    orphan.write_bytes(b"a mip level")
    (workspace / "broken.sfmr").write_bytes(b"not an archive")
    images = workspace / "images"
    images.mkdir()
    monkeypatch.chdir(images)

    result = _run()
    assert result.exit_code == 0, result.output
    assert _entries(workspace) == []
    assert not orphan.exists()
    assert "Nested workspaces:\n  undistorted\n" in result.output
    assert "Deleted 3 file(s):\n" in result.output
    assert "  undistorted/.sfm-mipmaps/gone.jpg-mip1-q95-gsRGB.jpg: " in result.output
    refused = result.output.split("Refused by the reader", 1)[1]
    assert re.search(r"^  broken\.sfmr: .+", refused, re.MULTILINE)


def _write_version(path, version):
    """An archive that holds a format version and nothing else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as out:
        metadata = json.dumps({"version": version}).encode()
        out.writestr("metadata.json.zst", zstd.compress(metadata))


def test_a_file_of_an_older_version_is_named_once(workspace):
    shutil.copy(SEOUL_BULL_DIR / SOLVE, workspace)
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", workspace)
    recon = SfmrReconstruction.load(str(workspace / SOLVE))
    sift = get_sift_path_from_recon(recon, recon.image_names[0])
    _write_version(sift, 1)
    older = workspace / "older.sfmr"
    _write_version(older, 15)

    report = clean_workspace(workspace, dry_run=True)
    refused = {Path(entry["path"]): entry["reason"] for entry in report["refused"]}
    assert set(refused) == {sift, older}
    assert refused[sift].startswith("it is a version 1 .sift file, and ")
    assert refused[older].startswith("it is a version 15 .sfmr file, and ")

    result = _run(workspace)
    assert result.exit_code == 0, result.output
    for path in (sift, older):
        assert result.output.count(path.name) == 1, result.output
        name = path.relative_to(workspace).as_posix()
        assert f"\n  {name}: {refused[path]}\n" in result.output


def test_a_file_that_cannot_be_judged_is_a_warning_and_a_failure(workspace):
    marker = {"version": 2, "mipmap_options": 3}
    (workspace / ".sfm-workspace.json").write_text(json.dumps(marker))
    result = _run(workspace)
    assert result.exit_code == 1
    assert _entries(workspace) == [f".sfm-cluster-patches/{UNUSED}.matches"]
    assert "Warning: .sfm-workspace.json: every cluster-patches file" in result.stderr
    # A warning of the run and one of the mipmap prune, each with the name once.
    assert result.stderr.count(".sfm-workspace.json") == 2, result.stderr
    assert re.search(r"Error: \d path\(s\) failed; see the warnings\.", result.stderr)


def test_a_workspace_that_cannot_be_cleaned_is_refused(workspace, tmp_path_factory):
    (workspace / ".sfm-workspace.json").write_text(json.dumps({"version": 1}))
    result = _run(workspace)
    assert result.exit_code == 1
    assert "is version 1, and this sfmtool cleans a version 2 workspace" in (
        result.output
    )
    assert len(_entries(workspace)) == 2
    with pytest.raises(ValueError, match="is version 1"):
        clean_workspace(workspace)

    empty = tmp_path_factory.mktemp("no_workspace")
    result = _run(empty)
    assert result.exit_code == 1
    assert "Error: No workspace file .sfm-workspace.json was found" in result.output
    with pytest.raises(FileNotFoundError):
        clean_workspace(empty)


def test_the_binding_reports_each_file_and_runs_through_a_progress(workspace):
    entered = []

    def collect(event):
        if isinstance(event, Event.Enter) and event.depth == 0:
            entered.append(event.phase)

    progress = Progress(on_event=collect)
    report = clean_workspace(workspace, dry_run=True, progress=progress)
    assert entered == [
        "find files",
        "read reconstructions",
        "read .sift files",
        "delete unused files",
        "prune mipmaps",
    ]
    reason = "no .sfmr file in the tree uses it"
    root = report["workspace_dir"]
    assert report == {
        "workspace_dir": root,
        "workspaces": [root],
        "dry_run": True,
        "files": [
            {
                "path": str(workspace / directory / f"{UNUSED}.{extension}"),
                "kind": kind,
                "outcome": "deleted",
                "reason": reason,
            }
            for directory, extension, kind in (
                (".sfm-sift-indexes", "kdf", "sift_index"),
                (".sfm-cluster-patches", "matches", "cluster_patches"),
            )
        ],
        "refused": [],
        "failed": [],
        "links": [],
    }
    assert len(_entries(workspace)) == 2

    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        clean_workspace(workspace, progress=cancelled)
    assert len(_entries(workspace)) == 2


def test_ws_help_lists_clean():
    result = CliRunner().invoke(main, ["ws", "--help"])
    assert result.exit_code == 0
    assert re.search(r"^  clean +Delete the SIFT indexes", result.output, re.MULTILINE)
