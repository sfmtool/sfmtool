# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfm ws mipmaps` end to end through Click, on a temporary workspace with a
photograph over the 1536 px threshold and one at it: a check before and after
a build, a build, and a prune, with what each prints and writes.

What counts as an orphan, and the guards on what a prune deletes, are tested
in Rust (`crates/sfmtool-core/src/camera/mipmap/prune/tests.rs`); these tests
check what the command adds."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main


_DEFAULT = {"jpeg_quality": 95, "full_resolution_jpeg_quality": 95}


def _workspace(root: Path, mipmap_options=_DEFAULT) -> tuple[Path, Path]:
    """A workspace at `root` with a 1600 x 100 photograph, out of core, and a
    1536 x 8 one, in core, in `images/`, and a text file there. Its file has
    `mipmap_options` when they are given, by default the qualities a new
    workspace records."""
    root.mkdir()
    config = {"version": 2}
    if mipmap_options is not None:
        config["mipmap_options"] = mipmap_options
    (root / ".sfm-workspace.json").write_text(json.dumps(config))
    images = root / "images"
    images.mkdir()
    rng = np.random.default_rng(5)
    for name, (width, height) in (("big.png", (1600, 100)), ("small.png", (1536, 8))):
        pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        cv2.imwrite(str(images / name), pixels)
    (images / "notes.txt").write_text("not an image")
    return images / "big.png", images / "small.png"


def _snapshot(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _mipmaps(*args):
    return CliRunner().invoke(main, ["ws", "mipmaps", *map(str, args)])


def test_ws_help_lists_mipmaps():
    result = CliRunner().invoke(main, ["ws", "--help"])
    assert result.exit_code == 0, result.output
    [line] = [
        line
        for line in result.output.splitlines()
        if line.strip().startswith("mipmaps")
    ]
    assert "Make the mipmaps of the large photographs" in line


def test_check_build_check_and_prune(tmp_path, monkeypatch):
    """A check before the build reports the missing mipmap and writes
    nothing, exiting with status 1; the build makes it; a check then finds it
    current and exits with 0; and once the photograph is deleted a prune
    deletes its files and keeps every other file."""
    root = tmp_path / "ws"
    big, small = _workspace(root)
    monkeypatch.chdir(root)
    before = _snapshot(root)

    result = _mipmaps("--check", "images")
    assert result.exit_code == 1, result.output
    assert result.output.splitlines() == [
        "Images: 2, 1 out of core and 1 in core",
        "Current mipmaps: 0 / 1 out-of-core image(s)",
        "Missing mipmaps: 1",
        "  images/big.png",
    ]
    assert _snapshot(root) == before

    result = _mipmaps("images")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "Images: 2, 1 out of core and 1 in core",
        "New mipmaps: 1 / 1 out-of-core image(s)",
    ]
    level_files = sorted((root / ".sfm-mipmaps" / "images").iterdir())
    assert [p.name for p in level_files] == [
        "big.png-mip0-q95.jpg",
        "big.png-mip1-q95-gsRGB.jpg",
        "big.png-mip2-q95-gsRGB.jpg",
    ]

    result = _mipmaps("--check", ".")
    assert result.exit_code == 0, result.output
    assert (
        result.output.splitlines()[1] == "Current mipmaps: 1 / 1 out-of-core image(s)"
    )

    big.unlink()
    stray = root / ".sfm-mipmaps" / "images" / "readme.txt"
    stray.write_text("not a mip level file")
    result = _mipmaps("--check", ".")
    assert result.exit_code == 1, result.output
    assert "Orphan files --prune would delete: 3" in result.output
    assert all(p.is_file() for p in level_files)

    result = _mipmaps("--prune", ".")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "Deleted 3 orphan file(s):",
        *(
            f"  .sfm-mipmaps/images/{p.name}: its photograph images/big.png no "
            "longer exists"
            for p in level_files
        ),
        "Kept 0 mip level file(s).",
    ]
    assert not any(p.exists() for p in level_files)
    assert stray.is_file() and small.is_file()
    assert (root / ".sfm-mipmaps" / "CACHEDIR.TAG").is_file()


def test_the_check_s_dry_run_prune_reports_through_the_check_s_progress(
    tmp_path, monkeypatch
):
    """`--check` hands its one `Progress` to both the check and the dry run of
    the prune, so the prune's counts and a Ctrl-C reach it too."""
    import sfmtool.photographs as photographs

    root = tmp_path / "ws"
    _workspace(root)
    monkeypatch.chdir(root)
    given = {}
    for name in ("check_mipmaps", "prune_mipmaps"):

        def recording(*args, _call=getattr(photographs, name), _name=name, **kwargs):
            given[_name] = kwargs.get("progress")
            return _call(*args, **kwargs)

        monkeypatch.setattr(photographs, name, recording)

    result = _mipmaps("--check", "images")
    assert result.exit_code == 1, result.output
    assert given["check_mipmaps"] is not None
    assert given["prune_mipmaps"] is given["check_mipmaps"]


@pytest.mark.parametrize(
    "mipmap_options, level_quality, full_quality, gamma",
    [
        (None, 95, 95, "sRGB"),
        (
            {
                "out_of_core_long_side": 4096,
                "jpeg_quality": 80,
                "full_resolution_jpeg_quality": 90,
                "gamma": 2.2,
            },
            80,
            90,
            "2.2",
        ),
    ],
    ids=["without-the-object", "with-the-retired-threshold"],
)
def test_the_workspace_s_options_name_the_files_and_the_threshold_is_1536(
    tmp_path, monkeypatch, mipmap_options, level_quality, full_quality, gamma
):
    """A workspace without `mipmap_options` makes its mipmaps with the default
    options, and one whose object holds the retired threshold of 4096 still
    puts the 1600 px photograph out of core, with the object's options. Once
    the qualities change, a prune deletes the files of the old ones."""
    root = tmp_path / "ws"
    _workspace(root, mipmap_options)
    monkeypatch.chdir(root)

    result = _mipmaps("images")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "Images: 2, 1 out of core and 1 in core",
        "New mipmaps: 1 / 1 out-of-core image(s)",
    ]
    level_files = sorted((root / ".sfm-mipmaps" / "images").iterdir())
    assert [p.name for p in level_files] == [
        "big.png-mip0-q%d.jpg" % full_quality,
        "big.png-mip1-q%d-g%s.jpg" % (level_quality, gamma),
        "big.png-mip2-q%d-g%s.jpg" % (level_quality, gamma),
    ]

    other = {"jpeg_quality": 70, "full_resolution_jpeg_quality": 70}
    (root / ".sfm-workspace.json").write_text(
        json.dumps({"version": 2, "mipmap_options": other})
    )
    result = _mipmaps("--prune", "images")
    assert result.exit_code == 0, result.output
    assert "Deleted 3 orphan file(s):" in result.output
    assert f"its quality {level_quality} is not the workspace's jpeg_quality, 70" in (
        result.output
    )
    assert list((root / ".sfm-mipmaps" / "images").iterdir()) == []


def test_check_and_prune_together_are_refused(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    _workspace(root)
    monkeypatch.chdir(root)
    result = _mipmaps("--check", "--prune", ".")
    assert result.exit_code == 2
    assert "Give --check or --prune, not both." in result.output


@pytest.mark.parametrize("flag", [[], ["--check"]])
def test_a_path_with_no_image_is_refused(tmp_path, monkeypatch, flag):
    root = tmp_path / "ws"
    _workspace(root)
    monkeypatch.chdir(root)
    empty = root / "empty"
    empty.mkdir()
    result = _mipmaps(*flag, "empty")
    assert result.exit_code == 2
    assert "There were no image files under the paths." in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--enable", "."],
        ["--out-of-core-long-side", "4096", "."],
        ["--jpeg-quality", "90", "."],
        ["--full-resolution-jpeg-quality", "90", "."],
    ],
)
def test_the_removed_enable_and_its_values_are_usage_errors(
    tmp_path, monkeypatch, args
):
    """`--enable` added `mipmap_options` to a workspace without them; every
    workspace now has mipmaps, so it and its three values are gone, and the
    workspace file is left as it is."""
    root = tmp_path / "ws"
    _workspace(root, mipmap_options=None)
    path = root / ".sfm-workspace.json"
    text = path.read_text()
    monkeypatch.chdir(root)
    result = _mipmaps(*args)
    assert result.exit_code == 2, result.output
    assert f"No such option '{args[0]}'" in result.output
    assert path.read_text() == text
    assert not (root / ".sfm-mipmaps").exists()
