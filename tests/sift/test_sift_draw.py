# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Which images `sfm sift --draw` draws and where it writes each drawing.

The drawing itself is replaced by a function that writes the image's text after
the word "drawn", so each output file says which image it was drawn from. Like
the function it replaces, it raises `FileNotFoundError` for an image with no
`.sift` file.
"""

from pathlib import Path

import pytest
from click.testing import CliRunner

import sfmtool._commands.sift as sift_command
from sfmtool._filenames import FoundFiles
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_for_image
from sfmtool.workspace import NOT_PHOTOGRAPHS_MARKER


@pytest.fixture(autouse=True)
def stub_drawing(monkeypatch):
    def draw(image_path, output_path, **_kwargs):
        # The directory is marked before its first drawing is written.
        assert any((p / NOT_PHOTOGRAPHS_MARKER).exists() for p in output_path.parents)
        if not sift_path(image_path).exists():
            raise FileNotFoundError(f"SIFT file not found for image {image_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("drawn " + image_path.read_text())

    monkeypatch.setattr(sift_command, "draw_sift_features", draw)


def sift_path(image_path: Path) -> Path:
    return get_sift_path_for_image(image_path, feature_tool="opencv")


def make_images(root: Path, *names: str, extracted: bool = True) -> None:
    """Files holding their own names, each with a `.sift` file if `extracted`."""
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        if extracted:
            sift_path(path).parent.mkdir(parents=True, exist_ok=True)
            sift_path(path).touch()


def run_draw(out: Path, *args: Path | str):
    args = ["sift", "--draw", str(out), "--tool", "opencv", *map(str, args)]
    return CliRunner().invoke(main, args)


def images_in(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text()
        for p in root.rglob("*")
        if p.suffix.lower() in (".jpg", ".png")
    }


def test_images_of_one_directory_are_drawn_flat(tmp_path):
    """The drawing keeps the extension as it is spelled, so two images that
    differ only in extension keep a drawing each."""
    make_images(tmp_path / "in", "x/a.JPG", "x/a.png")
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 0, result.output
    assert images_in(out) == {
        "a.sift.JPG": "drawn x/a.JPG",
        "a.sift.png": "drawn x/a.png",
    }
    assert f"Drew 2 of 2 images in {out}" in result.output


def test_images_of_one_name_in_several_directories_are_all_drawn(tmp_path):
    make_images(tmp_path / "in", "a.jpg", "x/a.jpg", "y/a.jpg", "y/z/a.jpg")
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 0, result.output
    assert images_in(out) == {
        f"{directory}a.sift.jpg": f"drawn {directory}a.jpg"
        for directory in ("", "x/", "y/", "y/z/")
    }


def test_a_later_run_draws_to_the_same_paths(tmp_path, monkeypatch):
    """The directories drawn into are below the searched one, and marked, so
    their drawings are left out and counted."""
    make_images(tmp_path, "images/a.jpg", "images/b.jpg")
    monkeypatch.chdir(tmp_path)
    expected = {
        "a.sift.jpg": "drawn images/a.jpg",
        "b.sift.jpg": "drawn images/b.jpg",
    }
    for out, left_out in (("viz1", 0), ("viz1", 2), ("viz2", 2)):
        result = run_draw(Path(out))
        assert result.exit_code == 0, result.output
        assert images_in(Path(out)) == expected
        assert (f"Left out {left_out} image(s)" in result.output) == (left_out > 0)
        assert (tmp_path / out / NOT_PHOTOGRAPHS_MARKER).exists()


def test_an_image_that_fails_is_counted_and_the_others_drawn(tmp_path):
    make_images(tmp_path / "in", "a.jpg", "c.jpg")
    make_images(tmp_path / "in", "b.jpg", extracted=False)
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 1
    assert set(images_in(out)) == {"a.sift.jpg", "c.sift.jpg"}
    assert f"Drew 2 of 3 images in {out}" in result.output


def test_names_that_differ_in_letter_case_do_not_share_a_drawing(tmp_path, monkeypatch):
    """Where the output directory ignores letter case, the second image is
    reported and the first one's drawing kept; elsewhere both are drawn."""
    make_images(tmp_path / "in", "x/a.jpg", "x/A.jpg")
    ignores_case = len(list((tmp_path / "in" / "x").glob("*.jpg"))) == 1
    images = [tmp_path / "in" / "x" / name for name in ("a.jpg", "A.jpg")]
    # A search on Windows lists such a pair as one image.
    monkeypatch.setattr(
        sift_command, "find_images", lambda *_a, **_k: FoundFiles(images)
    )
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    if ignores_case:
        assert result.exit_code == 1
        assert list(images_in(out)) == ["a.sift.jpg"]
        assert f"Error processing {images[1]}: its drawing would" in result.output
    else:
        assert result.exit_code == 0, result.output
        assert images_in(out) == {
            "a.sift.jpg": "drawn x/a.jpg",
            "A.sift.jpg": "drawn x/A.jpg",
        }
