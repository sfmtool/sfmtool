# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfmtool.workspace.upgrade_workspace`: the report it returns and the errors
it raises. The upgrade itself is tested in Rust
(`crates/sfmtool-core/src/workspace/upgrade/tests.rs`); these tests check
what the binding adds: the report as a dict, with `nothing_to_do`, the
keyword arguments, what it reports through a `Progress` and the exception types.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from sfmtool.fileio import read_camrig, read_camrig_metadata, verify_camrig
from sfmtool.progress import Event, Progress
from sfmtool.workspace import upgrade_workspace

from ...conftest import (
    TEST_DATA_DIR,
    relabel_camrig,
    rewrite_sfmr_as_version_16_without_keypoints,
)

KERRY_PARK_RIG = TEST_DATA_DIR / "images" / "kerry_park" / "kerry_park.camrig"


def _write_workspace(directory, version=2):
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "version": version,
        "feature_tool": "sfmtool",
        "feature_type": "sift-sfmtool",
        "feature_options": {"image_to_gray": {"formula": "G"}},
        "feature_prefix_dir": "features/sift-sfmtool-x",
    }
    (directory / ".sfm-workspace.json").write_text(json.dumps(config))
    return directory / ".sfm-workspace.json"


def _write_old_rig(path):
    shutil.copy(KERRY_PARK_RIG, path)
    relabel_camrig(path, 1)


def test_dry_run_reports_each_file_of_the_tree_and_writes_nothing(tmp_path):
    _write_workspace(tmp_path / "ws")
    _write_workspace(tmp_path / "ws" / "nested")
    rig = tmp_path / "ws" / "nested" / "old.camrig"
    _write_old_rig(rig)
    before = rig.read_bytes()
    report = upgrade_workspace(tmp_path / "ws", dry_run=True)
    assert rig.read_bytes() == before
    assert report["dry_run"] is True
    assert report["workspace_dir"] == str(tmp_path / "ws")
    assert report["workspaces"] == [
        str(tmp_path / "ws"),
        str(tmp_path / "ws" / "nested"),
    ]
    assert report["files"] == [
        {
            "path": str(rig),
            "kind": "camrig",
            "outcome": "not_converted",
            "reason": "the current reader refuses it, so it is left as it is: "
            f"{rig} is a version 1 .camrig file, and this sfmtool reads .camrig "
            "files of version 2 or later. sfmtool 0.4.1 is the last release that "
            "reads version 1: install it, run `sfm ws upgrade` on the workspace, "
            "then use the file with this release.",
        },
    ]
    assert report["linked_directories"] == []
    assert report["notes"] == []
    assert report["nothing_to_do"] is True


def test_the_reason_a_damaged_file_is_left_does_not_repeat_its_path(tmp_path):
    _write_workspace(tmp_path)
    for name in ("a.sfmr", "b.matches", "c.camrig", "d.kdf"):
        (tmp_path / name).write_bytes(b"not an archive")
    report = upgrade_workspace(tmp_path, dry_run=True)
    assert [Path(file["path"]).name for file in report["files"]] == [
        "a.sfmr",
        "b.matches",
        "c.camrig",
        "d.kdf",
    ]
    # One reason, so `sfm ws upgrade` prints the four files as one group.
    (reason,) = {file["reason"] for file in report["files"]}
    assert reason.startswith(
        "the current reader refuses it, so it is left as it is: ZIP error: "
    )
    assert str(tmp_path) not in reason


def test_run_reports_each_file_and_counts_its_progress(tmp_path):
    _write_workspace(tmp_path / "ws")
    rig = tmp_path / "ws" / "rig.camrig"
    shutil.copy(KERRY_PARK_RIG, rig)
    assert read_camrig_metadata(rig)["metadata"]["version"] == 2
    events = []
    progress = Progress(on_event=events.append)
    report = upgrade_workspace(tmp_path / "ws", progress=progress)
    assert report["dry_run"] is False
    assert report["files"] == [
        {"path": str(rig), "kind": "camrig", "outcome": "converted"}
    ]
    assert read_camrig_metadata(rig)["metadata"]["version"] == 3
    assert verify_camrig(rig) == (True, [])
    assert read_camrig(rig)["cameras"] == read_camrig(KERRY_PARK_RIG)["cameras"]
    # Its three phases, the walk counting the folder it listed and the
    # rewrite counting the one file it went through.
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["find files", "plan", "rewrite files"]
    counts = [(e.done, e.unit) for e in events if isinstance(e, Event.Count)]
    assert counts == [(1, "folder"), (1, "file")]
    count = progress.collected().count()
    assert (count.done, count.total, count.unit) == (1, 1, "file")
    assert report["nothing_to_do"] is False
    again = upgrade_workspace(tmp_path / "ws")
    assert [f["outcome"] for f in again["files"]] == ["already_current"]


def test_a_version_1_workspace_raises_value_error_naming_sfmtool_0_4_1(tmp_path):
    config = _write_workspace(tmp_path / "ws", version=1)
    with pytest.raises(ValueError) as raised:
        upgrade_workspace(tmp_path / "ws", dry_run=True)
    assert str(raised.value).startswith(f"the workspace file {config} is version 1")
    assert "sfmtool 0.4.1 is the last release" in str(raised.value)


def test_no_workspace_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="no workspace file"):
        upgrade_workspace(tmp_path)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs Unix permissions that stop this process",
)
def test_a_folder_that_cannot_be_listed_raises_os_error(tmp_path):
    _write_workspace(tmp_path / "ws")
    hidden = tmp_path / "ws" / "hidden"
    hidden.mkdir()
    hidden.chmod(0)
    try:
        with pytest.raises(OSError, match="failed to list .*hidden"):
            upgrade_workspace(tmp_path / "ws", dry_run=True)
    finally:
        hidden.chmod(0o755)


def test_a_version_16_sift_files_file_gets_its_keypoints_from_the_sift_files(
    seoul_bull_workspace,
):
    """A version 16 `sift_files` file without `tracks/keypoints_xy` is
    rewritten with the column, read from its `.sift` files."""
    from sfmtool.fileio import read_sfmr

    old = rewrite_sfmr_as_version_16_without_keypoints(
        seoul_bull_workspace, seoul_bull_workspace.with_name("v16.sfmr")
    )
    report = upgrade_workspace(seoul_bull_workspace.parent)
    (entry,) = [f for f in report["files"] if f["path"] == str(old)]
    assert entry["outcome"] == "converted", entry
    rewritten = read_sfmr(old)
    assert rewritten["metadata"]["version"] == 23
    assert rewritten["keypoints_xy"] is not None
    assert (
        rewritten["keypoints_xy"] == read_sfmr(seoul_bull_workspace)["keypoints_xy"]
    ).all()


def test_a_version_16_sift_files_file_without_its_sift_files_fails(
    seoul_bull_v16_without_keypoints,
):
    """Without the `.sift` files the column cannot be built, so the file fails
    with a reason naming the missing file, and is left as it was."""
    before = seoul_bull_v16_without_keypoints.read_bytes()
    report = upgrade_workspace(seoul_bull_v16_without_keypoints.parent)
    (entry,) = [
        f for f in report["files"] if f["path"] == str(seoul_bull_v16_without_keypoints)
    ]
    assert entry["outcome"] == "failed", entry
    assert ".sift: no such file" in entry["reason"]
    assert "Restore the .sift files" in entry["reason"]
    assert seoul_bull_v16_without_keypoints.read_bytes() == before
