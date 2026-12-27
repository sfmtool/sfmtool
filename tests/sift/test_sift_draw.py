# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Which images `sfm sift --draw` draws and where it writes each drawing.

The drawing itself is replaced by a function that writes the image's text after
the word "drawn", so each output file says which image it was drawn from. Like
the function it replaces, it raises `FileNotFoundError` for an image with no
`.sift` file.
"""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

import sfmtool._commands.sift as sift_command
from sfmtool._filenames import FoundFiles
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_for_image
from sfmtool.workspace import NAMED_IMAGE_LISTS_FILE_NAME


@pytest.fixture(autouse=True)
def stub_drawing(monkeypatch):
    def draw(image_path, output_path, **_kwargs):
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


@pytest.mark.parametrize(
    "out, path, unextracted",
    [("x", ".", "x/a.jpg"), ("y", "x", "y/a.jpg"), ("x", "x", None)],
    ids=["not-extracted", "not-given", "own-directory"],
)
def test_no_drawing_replaces_a_photograph(tmp_path, out, path, unextracted):
    """Not one whose features were never extracted, not one the command was
    not given, and not the image drawn from."""
    make_images(tmp_path, "x/a.jpg", "y/a.jpg")
    if unextracted:
        sift_path(tmp_path / unextracted).unlink()
    before = images_in(tmp_path)
    result = run_draw(tmp_path / out, tmp_path / path)
    after = images_in(tmp_path)
    assert {name: after[name] for name in before} == before
    drawings = {name for name in after if name not in before}
    assert (
        drawings
        == {
            ("x", "."): {"x/y/a.sift.jpg"},
            ("y", "x"): {"y/a.sift.jpg"},
            ("x", "x"): {"x/a.sift.jpg"},
        }[out, path]
    ), result.output


def test_a_later_run_draws_to_the_same_paths(tmp_path, monkeypatch):
    """Drawings already in the searched directory are left out and counted, in
    the output directory and in another one."""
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
        assert (f"Left out {left_out} drawing(s)" in result.output) == (left_out > 0)


def test_drawings_with_sift_files_are_left_out(tmp_path, monkeypatch):
    make_images(tmp_path, "images/a.jpg", "viz1/a.sift.jpg")
    monkeypatch.chdir(tmp_path)
    result = run_draw(Path("viz2"))
    assert result.exit_code == 0, result.output
    assert images_in(Path("viz2")) == {"a.sift.jpg": "drawn images/a.jpg"}


def test_extraction_leaves_drawings_out_unless_named(tmp_path, monkeypatch):
    make_images(tmp_path, "images/a.jpg", "viz/a.sift.jpg", "viz/b.sift.jpg")
    calls = []
    monkeypatch.setattr(
        sift_command,
        "image_files_to_sift_files",
        lambda filenames, **_kwargs: calls.append([f.name for f in filenames]),
    )
    args = ["sift", "--extract", "--tool", "opencv", str(tmp_path)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Left out 2 drawing(s)" in result.output
    result = CliRunner().invoke(main, [*args, str(tmp_path / "viz/b.sift.jpg")])
    assert result.exit_code == 0, result.output
    assert "Left out 1 drawing(s)" in result.output
    assert [sorted(names) for names in calls] == [["a.jpg"], ["a.jpg", "b.sift.jpg"]]


@pytest.fixture
def list_workspace(tmp_path, monkeypatch) -> Path:
    """Two images and, sorted before them, two drawings, with lists of all four
    files and of the drawings."""
    make_images(tmp_path, "b/a.jpg", "b/b.jpg", "a/a.sift.jpg", "a/b.sift.jpg")
    (tmp_path / ".sfm-workspace.json").write_text("{}")
    lists = {"all": [{"pattern": "*/*.jpg"}], "drawings": [{"pattern": "a/*.jpg"}]}
    (tmp_path / NAMED_IMAGE_LISTS_FILE_NAME).write_text(
        json.dumps({"version": 1, "named_image_lists": lists})
    )
    # The stub looks for the `.sift` files where no workspace is consulted.
    monkeypatch.setattr(
        f"{__name__}.sift_path",
        lambda p: get_sift_path_for_image(
            p, feature_tool="opencv", ignore_workspace=True
        ),
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_named_list_leaves_drawings_out_before_its_slice(list_workspace):
    result = run_draw(Path("out"), "-r", "all")
    assert result.exit_code == 0, result.output
    assert "Left out 2 drawing(s)" in result.output
    assert set(images_in(Path("out"))) == {"a.sift.jpg", "b.sift.jpg"}

    result = run_draw(Path("sliced"), "-r", "all[:1]")
    assert result.exit_code == 0, result.output
    assert images_in(Path("sliced")) == {"a.sift.jpg": "drawn b/a.jpg"}


def test_only_drawings_is_an_error(list_workspace):
    for args in (["a"], ["-r", "drawings"]):
        result = run_draw(Path("out"), *args)
        assert result.exit_code != 0
        assert "all drawings of `sfm sift --draw`" in result.output
        assert not Path("out").exists()


def test_a_drawing_named_directly_is_refused(tmp_path):
    make_images(tmp_path, "a.jpg", "A.SIFT.jpg")
    before = images_in(tmp_path)
    result = run_draw(tmp_path / "out", tmp_path / "a.jpg", tmp_path / "A.SIFT.jpg")
    assert result.exit_code == 2
    assert "Give the image it was drawn from" in result.output
    assert images_in(tmp_path) == before


def test_an_image_that_fails_is_counted_and_the_others_drawn(tmp_path):
    make_images(tmp_path / "in", "a.jpg", "c.jpg")
    make_images(tmp_path / "in", "b.jpg", extracted=False)
    out = tmp_path / "out"
    result = run_draw(out, tmp_path / "in")
    assert result.exit_code == 1
    assert set(images_in(out)) == {"a.sift.jpg", "c.sift.jpg"}
    assert f"Drew 2 of 3 images in {out}" in result.output
    assert "0.4.1" not in result.output


def test_a_plain_named_drawing_of_an_earlier_release_is_kept(tmp_path):
    """It has its photograph's name, so it is read as an image without a `.sift`
    file; the command says what it may be."""
    make_images(tmp_path, "images/a.jpg")
    make_images(tmp_path, "viz/a.jpg", extracted=False)
    result = run_draw(tmp_path / "viz", tmp_path)
    assert result.exit_code == 1
    assert images_in(tmp_path / "viz") == {
        "a.jpg": "viz/a.jpg",
        "images/a.sift.jpg": "drawn images/a.jpg",
    }
    assert "itself: 1. sfmtool 0.4.1 and earlier" in result.output
    assert "sfmtool 0.4.1 and earlier" in result.output


def test_a_file_in_place_of_the_output_directory_is_an_error(tmp_path):
    make_images(tmp_path, "a.jpg")
    for out, status, message in (
        (tmp_path / "a.jpg", 2, "is a file"),
        (tmp_path / "a.jpg" / "viz", 1, "Could not create"),
    ):
        result = run_draw(out, tmp_path)
        assert result.exit_code == status
        assert message in result.output
        assert (tmp_path / "a.jpg").read_text() == "a.jpg"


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
