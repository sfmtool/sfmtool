# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Which pairs `sfm epipolar --pairs-dir` draws, where it writes each picture,
and that neither mode of the command replaces a file it was not told to.

Except in the tests that take a real workspace, the drawing is replaced by a
function that writes the names of the pair, so each picture says what it shows.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import sfmtool._commands.epipolar as epipolar_command
from sfmtool.cli import main

from .conftest import file_bytes, link_directory, picture_bytes


@pytest.fixture
def pairs_run(tmp_path, monkeypatch):
    """Runs `--pairs-dir` on a stand-in reconstruction of the images named.

    An image whose file is missing fails to draw. Paths are relative to
    `tmp_path`, the workspace, and the photographs hold their own names.
    """

    def draw(recon, image1_name, image2_name, output_path, **_kwargs):
        if not (tmp_path / image1_name).exists():
            raise ValueError(f"cannot read {image1_name}")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(f"{image1_name} {image2_name}")

    recon = SimpleNamespace(
        workspace_dir=str(tmp_path), image_names=[], feature_source="sift_files"
    )
    monkeypatch.setattr(epipolar_command, "draw_epipolar_visualization", draw)
    monkeypatch.setattr(
        epipolar_command, "SfmrReconstruction", SimpleNamespace(load=lambda _: recon)
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "recon.sfmr").touch()

    def run(out, *names: str, missing: tuple[str, ...] = ()):
        recon.image_names = [*names, *missing]
        for name in names:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        return CliRunner().invoke(
            main, ["epipolar", "recon.sfmr", "--pairs-dir", str(out)]
        )

    return run


def pictures(out: Path) -> dict[str, str]:
    return {name: data.decode() for name, data in picture_bytes(out).items()}


def test_images_of_one_directory_are_drawn_flat(pairs_run):
    """Ordered by number and not by name, across a gap and a change of width."""
    result = pairs_run("out", "x/f_9.jpg", "x/f_10.jpg", "x/f_7.jpg")
    assert result.exit_code == 0, result.output
    assert pictures(Path("out")) == {
        "f_7.png": "x/f_7.jpg x/f_9.jpg",
        "f_9.png": "x/f_9.jpg x/f_10.jpg",
        "f_10.png": "x/f_10.jpg x/f_9.jpg",
    }
    assert "Drew 3 of 3 images in out" in result.output


def test_each_directory_is_paired_and_drawn_on_its_own(pairs_run):
    result = pairs_run(
        "out", "c/x/f_1.jpg", "c/y/f_1.jpg", "c/x/f_2.jpg", "c/y/f_2.jpg"
    )
    assert result.exit_code == 0, result.output
    assert pictures(Path("out")) == {
        f"{d}/f_{n}.png": f"c/{d}/f_{n}.jpg c/{d}/f_{3 - n}.jpg"
        for d in "xy"
        for n in (1, 2)
    }


def test_images_that_share_a_stem_are_all_drawn(pairs_run):
    """When two images of a directory share a stem, compared without regard to
    letter case, every picture of that directory keeps the extension."""
    result = pairs_run(
        "out",
        *("x/a_1.jpg", "x/a_2.jpg", "x/a_3.jpg", "x/A_1.png", "x/A_2.png"),
        *("y/a_1.jpg", "y/a_2.jpg"),
    )
    assert result.exit_code == 0, result.output
    assert pictures(Path("out")) == {
        "x/a_1.jpg.png": "x/a_1.jpg x/a_2.jpg",
        "x/a_2.jpg.png": "x/a_2.jpg x/a_3.jpg",
        "x/a_3.jpg.png": "x/a_3.jpg x/a_2.jpg",
        "x/A_1.png.png": "x/A_1.png x/A_2.png",
        "x/A_2.png.png": "x/A_2.png x/A_1.png",
        "y/a_1.png": "y/a_1.jpg y/a_2.jpg",
        "y/a_2.png": "y/a_2.jpg y/a_1.jpg",
    }


def test_images_without_a_neighbour_are_reported(pairs_run):
    result = pairs_run("out", "f_1.jpg", "f_2.jpg", "cover.jpg", "g_3.jpg")
    assert result.exit_code == 0, result.output
    assert set(pictures(Path("out"))) == {"f_1.png", "f_2.png"}
    assert (
        "Skipping 2 image(s) with no neighbour in a sequence: "
        "cover.jpg, g_3.jpg" in result.output
    )

    result = pairs_run("none", "x/f_1.jpg", "y/f_2.jpg", "cover.jpg")
    assert result.exit_code == 1
    assert "No adjacent pairs found" in result.output
    assert not Path("none").exists()


def test_a_pair_that_fails_is_reported_and_the_rest_are_drawn(pairs_run):
    result = pairs_run("out", "f_1.jpg", "f_3.jpg", missing=("f_2.jpg",))
    assert result.exit_code == 1
    assert "Error drawing f_2.jpg with f_3.jpg: cannot read f_2.jpg" in result.output
    assert "Drew 2 of 3 images in out" in result.output
    assert set(pictures(Path("out"))) == {"f_1.png", "f_3.png"}


def test_a_picture_never_replaces_one_of_the_same_run(pairs_run, monkeypatch):
    """As when two names differ only in letter case and the output's file
    system does not tell them apart."""
    monkeypatch.setattr(
        epipolar_command,
        "picture_paths",
        lambda names, _file_name: dict.fromkeys(names, "f.png"),
    )
    result = pairs_run("out", "f_1.jpg", "f_2.jpg")
    assert result.exit_code == 1
    assert "Error drawing f_2.jpg with f_1.jpg: its picture would" in result.output
    assert pictures(Path("out")) == {"f.png": "f_1.jpg f_2.jpg"}


PNGS = ("shots/f_1.png", "shots/f_2.png")


@pytest.mark.parametrize("out", ["shots", "SHOTS", "other/../shots", "link"])
def test_a_directory_of_photographs_is_refused(pairs_run, tmp_path, out):
    (tmp_path / "other").mkdir()
    (tmp_path / "shots").mkdir()
    link_directory(tmp_path / "shots", tmp_path / "link")
    if not Path(out).exists():
        pytest.skip("the file system tells letter case apart")
    result = pairs_run(out, *PNGS)
    assert file_bytes(tmp_path / "shots") == {
        "f_1.png": b"shots/f_1.png",
        "f_2.png": b"shots/f_2.png",
    }
    assert result.exit_code == 1
    assert "is not empty: it holds f_1.png, f_2.png" in result.output


def test_a_second_run_into_one_directory_is_refused(pairs_run):
    assert pairs_run("out", "f_1.jpg", "f_2.jpg").exit_code == 0
    Path("out/f_1.png").write_text("edited")
    before = file_bytes(Path("out"))
    result = pairs_run("out", "f_1.jpg", "f_2.jpg")
    assert result.exit_code == 1
    assert "sfm epipolar --pairs-dir writes only to a new or empty" in result.output
    assert file_bytes(Path("out")) == before


def test_real_pairs_leave_the_workspace_unchanged(seoul_bull_workspace):
    """The real drawing, once for each of the 17 images."""
    from sfmtool.fileio import read_image_rgb

    workspace = seoul_bull_workspace.parent
    before = file_bytes(workspace)
    out = workspace / "pairs"
    result = CliRunner().invoke(
        main,
        ["epipolar", str(seoul_bull_workspace), "--pairs-dir", str(out)]
        + ["--max-features", "5"],
    )
    assert result.exit_code == 0, result.output
    after = file_bytes(workspace)
    assert {name: after[name] for name in before} == before
    assert not any(name.startswith("pairs/") for name in before)
    assert set(after) - set(before) == {f"pairs/{name}" for name in file_bytes(out)}
    assert set(picture_bytes(out)) == {
        f"seoul_bull_sculpture_{n:02d}.png" for n in range(1, 18)
    }
    picture = read_image_rgb(out / "seoul_bull_sculpture_01.png")
    assert picture.shape == (480, 270, 3)


def test_the_second_image_of_a_pair_replaces_no_file(seoul_bull_workspace):
    """`--draw` names one file, which is replaced. The other's name is derived
    from it, so a file already there is kept and nothing is written."""
    out = seoul_bull_workspace.parent / "shots"
    out.mkdir()
    (out / "a.png").write_bytes(b"named")
    (out / "a_other.png").write_bytes(b"a photograph")

    def draw(*options: str):
        args = ["epipolar", str(seoul_bull_workspace), "1", "2", *options]
        args += ["--draw", str(out / "a.png"), "--max-features", "5"]
        return CliRunner().invoke(main, args)

    result = draw()
    assert result.exit_code == 1
    assert "already exists. Nothing was written." in result.output
    assert file_bytes(out) == {"a.png": b"named", "a_other.png": b"a photograph"}

    result = draw("--side-by-side")
    assert result.exit_code == 0, result.output
    assert (out / "a_other.png").read_bytes() == b"a photograph"
    assert (out / "a.png").read_bytes() != b"named"

    (out / "a_other.png").unlink()
    result = draw()
    assert result.exit_code == 0, result.output
    assert (out / "a_other.png").exists()
