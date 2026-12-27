# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Where `sfm sift --draw` writes each drawing.

The drawing itself is replaced by a function that writes the image's bytes after
the word "drawn", so each output file says which image it was drawn from.
"""

from pathlib import Path

import pytest
from click.testing import CliRunner

import sfmtool._commands.sift as sift_command
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_for_image


@pytest.fixture(autouse=True)
def stub_drawing(monkeypatch):
    def draw(image_path, output_path, **_kwargs):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("drawn " + image_path.read_text())

    monkeypatch.setattr(sift_command, "draw_sift_features", draw)


def make_images(root: Path, *names: str) -> None:
    """Files holding their own names, each with a `.sift` file."""
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        sift_path = get_sift_path_for_image(path, feature_tool="opencv")
        sift_path.parent.mkdir(parents=True, exist_ok=True)
        sift_path.touch()


def run_draw(out: Path, *paths: Path):
    args = ["sift", "--draw", str(out), "--tool", "opencv", *map(str, paths)]
    return CliRunner().invoke(main, args)


def files_in(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_images_of_one_directory_are_drawn_flat(tmp_path):
    """Two images that differ only in extension keep a drawing each."""
    make_images(tmp_path / "in", "x/a.jpg", "x/a.png")
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 0, result.output
    assert files_in(out) == {"a.jpg": "drawn x/a.jpg", "a.png": "drawn x/a.png"}


def test_images_of_one_name_in_several_directories_are_all_drawn(tmp_path):
    make_images(tmp_path / "in", "a.jpg", "x/a.jpg", "y/a.jpg", "y/z/a.jpg")
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 0, result.output
    assert files_in(out) == {
        name: f"drawn {name}" for name in ("a.jpg", "x/a.jpg", "y/a.jpg", "y/z/a.jpg")
    }


@pytest.mark.parametrize("out", ["in/x", "in"])
def test_a_drawing_never_replaces_an_image(tmp_path, out):
    """Drawing into the images' directory, or into the directory above it when
    that gives the images' own paths, is refused before any drawing."""
    make_images(tmp_path / "in", "x/a.jpg", "x/b.jpg", "y/a.jpg")
    before = files_in(tmp_path)
    paths = [tmp_path / "in"] if out == "in" else [tmp_path / "in" / "x"]
    result = run_draw(tmp_path / out, *paths)
    assert result.exit_code == 2
    assert "would replace the image" in result.output
    assert files_in(tmp_path) == before


def test_a_second_run_leaves_out_the_drawings_of_the_first(tmp_path, monkeypatch):
    """With the output directory inside the searched one, a second run finds
    the first one's drawings and still writes the same files."""
    make_images(tmp_path, "images/a.jpg", "images/b.jpg")
    monkeypatch.chdir(tmp_path)
    out = Path("viz")
    first = run_draw(out)
    assert first.exit_code == 0, first.output
    assert "Left out" not in first.output
    expected = {"a.jpg": "drawn images/a.jpg", "b.jpg": "drawn images/b.jpg"}
    assert files_in(out) == expected

    second = run_draw(out)
    assert second.exit_code == 0, second.output
    assert "Left out 2 image(s) in viz that have no .sift file" in second.output
    assert files_in(out) == expected


def test_an_image_in_the_output_directory_with_features_is_used(tmp_path):
    """Only files with no `.sift` file are left out, so an image in the output
    directory is drawn, or protected, like any other."""
    make_images(tmp_path / "in", "a.jpg", "viz/a.jpg")
    before = files_in(tmp_path)
    result = run_draw(tmp_path / "in" / "viz", tmp_path / "in")
    assert result.exit_code == 2
    assert "would replace the image" in result.output
    assert files_in(tmp_path) == before


def test_names_that_differ_in_letter_case_do_not_share_a_drawing(tmp_path, monkeypatch):
    """Where the output directory ignores letter case, the second image is
    reported and the first one's drawing kept; elsewhere both are drawn."""
    make_images(tmp_path / "in", "x/a.jpg", "x/A.jpg")
    ignores_case = len(list((tmp_path / "in" / "x").glob("*.jpg"))) == 1
    images = [tmp_path / "in" / "x" / name for name in ("a.jpg", "A.jpg")]
    # A search on Windows lists such a pair as one image.
    monkeypatch.setattr(sift_command, "expand_paths", lambda *_a, **_k: images)
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 0, result.output
    if ignores_case:
        assert list(files_in(out)) == ["a.jpg"]
        assert f"{images[1]} was not drawn" in result.output
    else:
        assert files_in(out) == {"a.jpg": "drawn x/a.jpg", "A.jpg": "drawn x/A.jpg"}
