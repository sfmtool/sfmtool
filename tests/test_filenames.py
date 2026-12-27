# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from pathlib import Path

import pytest

from sfmtool._filenames import (
    FoundFiles,
    LeftOut,
    expand_paths,
    find_files,
    group_by_directory,
    normalize_workspace_path,
    flat_picture_paths,
    picture_paths,
    sift_drawing_name,
)
from sfmtool.workspace import PHOTOGRAPH_EXTENSIONS, is_sift_drawing_file_name


def test_expand_paths(tmp_path: Path):
    """Tests that expand_paths correctly expands directories and filters files."""
    dir1 = tmp_path / "dir1"
    dir1.mkdir()
    (dir1 / "image1.jpg").touch()
    (dir1 / "image2.png").touch()
    (dir1 / "image3.JPG").touch()  # Uppercase extension
    (dir1 / "data.txt").touch()

    dir2 = tmp_path / "dir2"
    dir2.mkdir()
    (dir2 / "photo10.jpeg").touch()
    (dir2 / "photo11.jpg").touch()

    file_outside = tmp_path / "other_file.txt"
    file_outside.touch()

    # Case 1: Basic expansion of directories and files
    paths = [dir1, file_outside]
    result = expand_paths(paths)
    assert len(result) == 5  # 4 in dir1 + file_outside
    assert file_outside in result
    assert all(isinstance(p, Path) for p in result)

    # Case 2: Filter by extensions
    paths = [dir1, dir2]
    result = expand_paths(paths, extensions=(".jpg", ".jpeg"))
    assert set(result) == {
        dir1 / "image1.jpg",
        dir1 / "image3.JPG",
        dir2 / "photo10.jpeg",
        dir2 / "photo11.jpg",
    }

    # Case 3: Filter by numbers
    paths = [dir1, dir2]
    result = expand_paths(paths, numbers={1, 10})
    assert set(result) == {dir1 / "image1.jpg", dir2 / "photo10.jpeg"}

    # Case 4: Filter individual file paths by numbers (e.g., from glob expansion)
    file1 = dir1 / "image1.jpg"
    file2 = dir1 / "image2.png"
    file10 = dir2 / "photo10.jpeg"
    paths = [file1, file2, file10]
    result = expand_paths(paths, numbers={1, 10})
    assert set(result) == {file1, file10}


def test_expand_paths_recursive(tmp_path: Path):
    """Tests that expand_paths recursively finds images in subdirectories."""
    # Simulate rig layout: images/fisheye_left/, images/fisheye_right/
    images_dir = tmp_path / "images"
    left_dir = images_dir / "fisheye_left"
    right_dir = images_dir / "fisheye_right"
    left_dir.mkdir(parents=True)
    right_dir.mkdir(parents=True)

    (left_dir / "frame_000001.jpg").touch()
    (left_dir / "frame_000002.jpg").touch()
    (right_dir / "frame_000001.jpg").touch()
    (right_dir / "frame_000002.jpg").touch()

    # Also put a non-image file in a subdirectory
    (left_dir / "thumbs.db").touch()

    # Case 1: Recursive discovery finds all files
    result = expand_paths([images_dir])
    assert len(result) == 5  # 4 jpg + 1 thumbs.db

    # Case 2: Recursive discovery with extension filter
    result = expand_paths([images_dir], extensions=(".jpg", ".jpeg"))
    assert len(result) == 4
    assert left_dir / "frame_000001.jpg" in result
    assert right_dir / "frame_000002.jpg" in result

    # Case 3: Recursive discovery with number filter
    result = expand_paths([images_dir], extensions=(".jpg",), numbers={1})
    assert set(result) == {
        left_dir / "frame_000001.jpg",
        right_dir / "frame_000001.jpg",
    }

    # Case 4: Deeper nesting
    deep_dir = images_dir / "seq1" / "sensor_a"
    deep_dir.mkdir(parents=True)
    (deep_dir / "img1.png").touch()
    result = expand_paths([images_dir], extensions=(".png",))
    assert deep_dir / "img1.png" in result


def test_expand_paths_lists_a_file_once(tmp_path: Path, monkeypatch):
    """A file that several paths name is listed once, at its first place,
    spelled as a directory lists it or else as the first path spells it."""
    images = tmp_path / "images"
    (images / "sub").mkdir(parents=True)
    (images / "a_1.jpg").touch()
    (images / "sub" / "a_2.jpg").touch()
    monkeypatch.chdir(tmp_path)
    a = Path("images/a_1.jpg")
    b = Path("images/sub/a_2.jpg")

    # Two different files stay two, in the order given, not a sorted one.
    assert expand_paths([b, a]) == [b, a]
    # The same path again.
    assert expand_paths([b, a, b, a]) == [b, a]
    # A file and then the directory that holds it, and the reverse.
    assert expand_paths([b, "images"]) == [b, a]
    assert sorted(expand_paths(["images", a, b])) == sorted([a, b])
    # A directory and one nested in it.
    assert sorted(expand_paths(["images", "images/sub"])) == sorted([a, b])
    # Other spellings: `..` folded, and absolute. The first one is kept.
    other = "images/../images/a_1.jpg"
    assert expand_paths([a, other, tmp_path / a]) == [a]
    assert expand_paths([other, a]) == [Path(other)]
    # A directory's listing gives the spelling, whether it comes before or after.
    assert expand_paths([other, b, "images"]) == [a, b]
    assert expand_paths(["images/sub", tmp_path / b]) == [b]
    # Of two directories, the first one's listing does.
    assert sorted(expand_paths(["images", tmp_path / "images"])) == sorted([a, b])
    # `numbers` counts the file once too.
    assert expand_paths(["images", b], numbers={2}) == [b]


def test_expand_paths_compares_letter_case_as_the_system_does(tmp_path: Path):
    """Paths that differ only in letter case are one file on Windows. Elsewhere
    they are listed as two."""
    lower, upper = tmp_path / "a_1.jpg", tmp_path / "A_1.JPG"
    result = [p.name for p in expand_paths([lower, upper])]
    if os.name == "nt":
        assert result == ["a_1.jpg"]
    else:
        assert result == ["a_1.jpg", "A_1.JPG"]


@pytest.mark.skipif(os.name != "nt", reason="paths differ by letter case elsewhere")
def test_expand_paths_gives_a_listed_file_its_own_letter_case(tmp_path: Path):
    """A path typed in another letter case than the file's does not rename it
    when a directory in the paths lists it, so its sequence stays whole."""
    for i in (1, 2, 3):
        (tmp_path / f"a_{i}.jpg").touch()
    result = expand_paths([tmp_path / "A_1.JPG", tmp_path])
    assert result[0].name == "a_1.jpg"
    assert sorted(p.name for p in result) == ["a_1.jpg", "a_2.jpg", "a_3.jpg"]


class TestNormalizeWorkspacePath:
    """Tests for normalize_workspace_path function."""

    def test_simple_relative_path(self):
        """Test that simple relative paths are preserved."""
        assert normalize_workspace_path("images/img001.jpg") == "images/img001.jpg"
        assert (
            normalize_workspace_path("data/subset/file.txt") == "data/subset/file.txt"
        )
        assert normalize_workspace_path("file.jpg") == "file.jpg"

    def test_path_object_input(self):
        """Test that Path objects are accepted."""
        assert (
            normalize_workspace_path(Path("images/img001.jpg")) == "images/img001.jpg"
        )

    def test_windows_backslashes_converted(self):
        """Test that Windows backslashes are converted to POSIX forward slashes."""
        assert normalize_workspace_path("images\\img001.jpg") == "images/img001.jpg"
        assert (
            normalize_workspace_path("data\\subset\\file.txt") == "data/subset/file.txt"
        )

    def test_mixed_separators(self):
        """Test that mixed separators are normalized."""
        assert (
            normalize_workspace_path("images\\subset/file.txt")
            == "images/subset/file.txt"
        )

    def test_dotdot_normalization_ok(self):
        """Test that internal '..' are normalized when they don't escape."""
        # "images/../file.jpg" -> "file.jpg"
        assert normalize_workspace_path("images/../file.jpg") == "file.jpg"
        # "a/b/../c/file.jpg" -> "a/c/file.jpg"
        assert normalize_workspace_path("a/b/../c/file.jpg") == "a/c/file.jpg"

    def test_dot_normalization(self):
        """Test that '.' components are removed."""
        assert normalize_workspace_path("./images/file.jpg") == "images/file.jpg"
        assert normalize_workspace_path("images/./file.jpg") == "images/file.jpg"
        assert normalize_workspace_path("./file.jpg") == "file.jpg"

    def test_double_slashes(self):
        """Test that double slashes are collapsed."""
        assert normalize_workspace_path("images//file.jpg") == "images/file.jpg"
        assert normalize_workspace_path("a///b//c/file.jpg") == "a/b/c/file.jpg"

    def test_trailing_slash_removed(self):
        """Test that trailing slashes are handled."""
        # Trailing slashes in directory paths
        assert normalize_workspace_path("images/") == "images"

    def test_escape_attempt_leading_dotdot(self):
        """Test that paths starting with '..' are rejected."""
        with pytest.raises(ValueError, match="cannot escape workspace"):
            normalize_workspace_path("../outside/file.jpg")

        with pytest.raises(ValueError, match="cannot escape workspace"):
            normalize_workspace_path("../../file.jpg")

    def test_escape_attempt_after_normalization(self):
        """Test that paths that escape after normalization are rejected."""
        # "a/../../../b.jpg" normalizes to "../b.jpg" which escapes
        with pytest.raises(ValueError, match="cannot escape workspace"):
            normalize_workspace_path("a/../../b.jpg")

    def test_absolute_unix_path_rejected(self):
        """Test that absolute Unix paths are rejected."""
        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("/home/user/file.jpg")

        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("/etc/passwd")

    def test_absolute_windows_path_rejected(self):
        """Test that absolute Windows paths are rejected."""
        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("C:\\Users\\file.jpg")

        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("D:\\data\\file.txt")

    def test_absolute_windows_backslash_path_rejected(self):
        """Test that Windows paths starting with backslash are rejected."""
        # Paths starting with single backslash are absolute on Windows
        # (relative to root of current drive)
        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("\\home\\path\\to\\file.jpg")

        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("\\data\\file.txt")

    def test_windows_unc_path_rejected(self):
        """Test that Windows UNC paths are rejected."""
        with pytest.raises(ValueError, match="must be relative"):
            normalize_workspace_path("\\\\server\\share\\file.jpg")

    def test_windows_drive_letter_without_backslash(self):
        """Test that Windows partial relative paths like 'D:file' are rejected."""
        with pytest.raises(ValueError, match="Windows drive path"):
            normalize_workspace_path("D:file.jpg")

        with pytest.raises(ValueError, match="Windows drive path"):
            normalize_workspace_path("C:data/file.txt")

    def test_empty_path(self):
        """Test handling of empty paths."""
        # Empty string normalizes to empty string
        assert normalize_workspace_path("") == ""

    def test_complex_valid_path(self):
        """Test a complex but valid path."""
        # This should normalize: "a/b/c/../d/./e" -> "a/b/d/e"
        assert normalize_workspace_path("a/b/c/../d/./e/file.jpg") == "a/b/d/e/file.jpg"


def test_expand_paths_skips_the_mipmap_directory(tmp_path: Path):
    """A directory's expansion leaves out the mip level files under
    `.sfm-mipmaps`, so `sfm sift --extract .` at a workspace root does not take
    them for images; a file named on its own is still kept."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "IMG_0001.JPG").touch()
    mip = tmp_path / ".sfm-mipmaps" / "images" / "IMG_0001.JPG-mip1-q95-gsRGB.jpg"
    mip.parent.mkdir(parents=True)
    mip.touch()
    nested = tmp_path / "images" / ".sfm-mipmaps" / "x.jpg-mip1-q95-gsRGB.jpg"
    nested.parent.mkdir()
    nested.touch()

    result = expand_paths([tmp_path], extensions=(".jpg",))
    assert result == [tmp_path / "images" / "IMG_0001.JPG"]
    assert expand_paths([mip]) == [mip]


def test_group_by_directory_folds_relative_absolute_and_nested_paths(
    tmp_path: Path, monkeypatch
):
    """Paths to one directory make one group however they are spelled, and a
    directory below another is a group of its own."""
    monkeypatch.chdir(tmp_path)
    paths = [
        Path("a/f_1.jpg"),
        tmp_path / "a" / "f_2.jpg",
        Path("b/../a/f_3.jpg"),
        Path("a/sub/f_1.jpg"),
        Path("b/f_1.jpg"),
    ]
    assert group_by_directory(paths) == {
        ("a",): paths[:3],
        ("a", "sub"): paths[3:4],
        ("b",): paths[4:],
    }


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path rules")
def test_group_by_directory_on_windows():
    """Letter case and separators do not divide a directory, and directories
    of one path on two drives are two groups."""
    paths = [Path("C:/w/A/f_1.jpg"), Path(r"c:\W\a\f_2.jpg"), Path("C:/w/b/f_1.jpg")]
    assert group_by_directory(paths) == {("A",): paths[:2], ("b",): paths[2:]}

    paths = [
        Path("C:/w/a/f_1.jpg"),
        Path("D:/w/a/f_1.jpg"),
        Path("//server/share/w/a/f_1.jpg"),
        Path("//nas_1/data/a/f_1.jpg"),
        Path("//nas/1_data/a/f_1.jpg"),
    ]
    assert group_by_directory(paths) == {
        ("C", "w", "a"): paths[:1],
        ("D", "w", "a"): paths[1:2],
        ("UNC", "server", "share", "w", "a"): paths[2:3],
        ("UNC", "nas_1", "data", "a"): paths[3:4],
        ("UNC", "nas", "1_data", "a"): paths[4:],
    }


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path rules")
def test_group_by_directory_reads_past_a_device_prefix():
    r"""A leading `\\?\` or `\\.\` neither divides a directory nor enters a key."""
    paths = [
        Path(r"\\?\C:\w\a\f_1.jpg"),
        Path(r"C:\w\a\f_2.jpg"),
        Path(r"\\.\C:\w\a\f_3.jpg"),
        Path(r"\\?\UNC\nas\data\a\f_1.jpg"),
        Path(r"\\nas\data\a\f_2.jpg"),
        Path(r"\\?\Volume{12-34}\a\f_1.jpg"),
    ]
    assert group_by_directory(paths) == {
        ("C", "w", "a"): paths[:3],
        ("UNC", "nas", "data", "a"): paths[3:5],
        ("Volume{12-34}", "a"): paths[5:],
    }
    assert group_by_directory(paths[:3]) == {(): paths[:3]}


def test_a_sift_drawing_is_known_by_its_name():
    """The names `sift_drawing_name` gives are the ones the Rust rule knows, in
    any directory, and no name of an image or a feature file is."""
    images = ["a.jpg", "a.JPG", "a.b.png", "a.webp", "sift.jpg", "a_sift.jpg"]
    drawings = [sift_drawing_name(name) for name in images]
    assert drawings[:3] == ["a.sift.jpg", "a.sift.JPG", "a.b.sift.png"]
    assert all(is_sift_drawing_file_name(Path("viz") / name) for name in drawings)
    assert is_sift_drawing_file_name("viz/A.SIFT.jpg")
    for name in [*images, "a.jpg.sift", "a.sift", "x.sift.d/a.jpg"]:
        assert not is_sift_drawing_file_name(name), name


def test_a_directory_s_drawings_are_left_out_and_counted_once(tmp_path):
    """A drawing named directly is kept and not counted, one that two
    directories list counts once, and one the extension or the number filter
    drops is not counted."""
    for name in ("a_1.jpg", "v/a_1.sift.jpg", "v/b.SIFT.JPG", "v/c.sift.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    photo, named = tmp_path / "a_1.jpg", tmp_path / "v/b.SIFT.JPG"
    kinds = {"extensions": PHOTOGRAPH_EXTENSIONS}
    both = [tmp_path, tmp_path / "v"]
    assert find_files(both, **kinds) == FoundFiles([photo], LeftOut(2))
    found = find_files([named, *both], **kinds)
    assert found == FoundFiles([named, photo], LeftOut(1))
    assert find_files(both, **kinds, numbers=[1]) == FoundFiles([photo])
    assert expand_paths(both, **kinds) == [photo]


def _paths(function, *names: str) -> list[str]:
    paths = function(names, lambda stem: f"{stem}_x.png")
    assert list(paths) == list(names)
    return [str(path) for path in paths.values()]


@pytest.mark.parametrize(
    "names, expected",
    [
        ((), []),
        (("a.jpg", "b.jpg"), ["a_x.png", "b_x.png"]),
        # The directory that holds every image is left out, and no other.
        (("i/p/a.jpg", "i/q/a.jpg"), ["p/a_x.png", "q/a_x.png"]),
        (("i/a.jpg", "i/q/a.jpg"), ["a_x.png", "q/a_x.png"]),
        # Every image of a directory keeps its extension when two need it.
        (
            ("p/a.jpg", "p/A.png", "p/b.jpg", "q/b.jpg"),
            ["p/a.jpg_x.png", "p/A.png_x.png", "p/b.jpg_x.png", "q/b_x.png"],
        ),
        (("p/a.jpg", "P/a.png"), ["p/a.jpg_x.png", "P/a.png_x.png"]),
    ],
)
def test_picture_paths_keep_the_directories(names, expected):
    assert _paths(picture_paths, *names) == expected


@pytest.mark.parametrize(
    "names, expected",
    [
        ((), []),
        (("i/a.jpg", "i/b.jpg"), ["i__a_x.png", "i__b_x.png"]),
        (("p/a.v1.jpg", "q/a.jpg"), ["p__a.v1_x.png", "q__a_x.png"]),
        # One pair that would share a name moves every image.
        (("i/a.jpg", "i/a.png", "j/b.jpg"), None),
        (("p/a.jpg", "p__a.jpg"), None),
        (("p/a.jpg", "q/b.jpg", "P/A.png"), None),
    ],
)
def test_flat_picture_paths_keep_the_directories_only_where_names_meet(names, expected):
    if expected is None:
        expected = _paths(picture_paths, *names)
        assert len({path.casefold() for path in expected}) == len(names)
    assert _paths(flat_picture_paths, *names) == expected
