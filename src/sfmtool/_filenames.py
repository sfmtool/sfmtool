# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import functools
import ntpath
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

from .workspace import (
    is_sift_drawing_file_name,
    nested_workspace_of,
    number_from_filename,
)

__all__ = [
    "FoundFiles",
    "LeftOut",
    "expand_paths",
    "find_files",
    "group_by_directory",
    "leave_out_drawings",
    "nested_workspace_finder",
    "sift_drawing_name",
    "picture_paths",
    "flat_picture_paths",
    "normalize_workspace_path",
    "MIPMAP_DIR_NAME",
    "under_mipmap_directory",
]

# The directory at a workspace root that holds its mip level files, named as
# `sfmtool_core::camera::mipmap::MIPMAP_DIR_NAME` names it. Every search for a
# workspace's images skips it, since the mip level files are JPEGs named
# after the photographs they reduce.
MIPMAP_DIR_NAME = ".sfm-mipmaps"


def under_mipmap_directory(path: Path, root: Path) -> bool:
    """Whether `path`, a path below `root`, lies under a directory named
    `.sfm-mipmaps` at or below `root`.

    The searches that walk a directory for image files (`find_files`, the
    rig-config converter and the `.camrig` pattern matcher) skip such paths,
    so a search from a workspace root never takes a mip level file for an
    image.
    """
    return MIPMAP_DIR_NAME in path.relative_to(root).parts[:-1]


def has_extension(path: Path, extensions: tuple[str, ...]) -> bool:
    """Whether `path` ends in one of `extensions` (such as
    `sfmtool.workspace.PHOTOGRAPH_EXTENSIONS`, each lower case with its
    leading `.`), compared without regard to case.

    This is the test `find_files` keeps a directory's files by, and the one
    a command applies to the members of a named image list, so the two select
    the same image files.
    """
    return path.suffix.lower() in extensions or path.name.lower().endswith(extensions)


def sift_drawing_name(image_name: str) -> str:
    """The file name `sfm sift --draw` gives the drawing of the image file
    `image_name`: `.sift` before the extension, `frame_01.sift.jpg` for
    `frame_01.jpg`. Two different names give two different names."""
    path = Path(image_name)
    return f"{path.stem}.sift{path.suffix}"


def leave_out_drawings[T: (str, Path)](paths: Iterable[T]) -> tuple[list[T], int]:
    """`paths`, the files a search or a pattern found, without those
    `sfmtool.workspace.is_sift_drawing_file_name` holds for, and how many of
    those there were."""
    paths = list(paths)
    kept = [path for path in paths if not is_sift_drawing_file_name(path)]
    return kept, len(paths) - len(kept)


def nested_workspace_finder(searched: Path) -> Callable[[Path], Path | None]:
    """A function that gives the nested workspace a file that a search of the
    directory `searched` found is in, or None: a workspace below `searched`,
    whose files the search leaves out
    (`sfmtool.workspace.nested_workspace_of`). It asks once per directory."""

    @functools.cache
    def of_directory(directory: Path) -> Path | None:
        return nested_workspace_of(directory, searched)

    return lambda file: of_directory(file.parent)


@dataclass(frozen=True)
class LeftOut:
    """How many image files a search found and did not take: the drawings of
    `sfm sift --draw`, and the images in nested workspaces, with one of those
    workspaces. A drawing in a nested workspace is in neither count, since it
    is no image of that workspace either."""

    drawings: int = 0
    nested: int = 0
    nested_workspace: str | Path | None = None

    @classmethod
    def of_nested(
        cls, workspaces: Iterable[str | Path], *, drawings: int = 0
    ) -> "LeftOut":
        """The drawings, and an image in each of `workspaces`, the nested
        workspace of each image left out."""
        workspaces = list(workspaces)
        return cls(drawings, len(workspaces), next(iter(workspaces), None))

    @classmethod
    def total(cls, parts: Iterable["LeftOut"]) -> "LeftOut":
        """The sum of `parts`, with the first nested workspace of them."""
        parts = list(parts)
        workspaces = (p.nested_workspace for p in parts if p.nested)
        return cls(
            sum(p.drawings for p in parts),
            sum(p.nested for p in parts),
            next(workspaces, None),
        )

    def __bool__(self) -> bool:
        return bool(self.drawings or self.nested)

    def lines(self) -> list[str]:
        """The lines a command prints about the files left out, one for each
        reason there is."""
        lines = []
        if self.drawings:
            lines.append(
                f"Left out {self.drawings} drawing(s) of `sfm sift --draw`, named "
                "with .sift before the extension"
            )
        if self.nested:
            lines.append(
                f"Left out {self.nested} image(s) in nested workspaces, such as "
                f"{self.nested_workspace}; to use a nested workspace's images, "
                "name its directory"
            )
        return lines

    def nothing_else_message(self, where: str) -> str:
        """The error for a search that found no image but these. `where` says
        what they are of, such as `in images`."""
        drawings = (
            "drawings of `sfm sift --draw`, named with .sift before the extension"
        )
        nested = f"in nested workspaces, such as {self.nested_workspace}"
        if not self.nested:
            why = f"are all {drawings}"
        elif not self.drawings:
            why = f"are all {nested}"
        else:
            why = f"are {self.drawings} {drawings}, and {self.nested} {nested}"
        advice = []
        if self.drawings:
            advice.append("Give the images the drawings were drawn from.")
        if self.nested:
            advice.append("To use a nested workspace's images, name its directory.")
        count = self.drawings + self.nested
        return " ".join([f"The {count} image file(s) {where} {why}.", *advice])


@dataclass(frozen=True)
class FoundFiles:
    """The files a search found, and what it left out of them."""

    paths: list[Path]
    left_out: LeftOut = LeftOut()


def expand_paths(
    paths: Iterable[str | Path],
    *,
    extensions: tuple[str, ...] | None = None,
    numbers: Iterable[int] | None = None,
) -> list[Path]:
    """The files `find_files` finds, without the count of what it left
    out: `paths` with each directory replaced by the files below it."""
    return find_files(paths, extensions=extensions, numbers=numbers).paths


def find_files(
    paths: Iterable[str | Path],
    *,
    extensions: tuple[str, ...] | None = None,
    numbers: Iterable[int] | None = None,
) -> FoundFiles:
    """
    Given a list of file and directory paths, keeps all the files and expands
    the directories recursively. If extensions or numbers are not None, they
    filter the list of paths from directories. A directory's expansion skips
    every file under a directory named `.sfm-mipmaps`, where a workspace keeps
    its mip level files.

    A directory's expansion also leaves out the drawings of `sfm sift --draw`,
    the files `sfmtool.workspace.is_sift_drawing_file_name` holds for, and the
    result counts them, each once. A drawing that `paths` names itself is kept
    and not counted.

    It leaves out the files of nested workspaces too: those under a directory
    below the searched one that holds a `.sfm-workspace.json`, which belong to
    that workspace. The result counts them, each once, without the drawings
    among them. A directory in `paths` is searched even when it is such a
    workspace or in one, and a file that `paths` names is kept.

    A file that several of `paths` name, such as a directory and a file in it,
    is listed once, at its first place. It is spelled as the first directory in
    `paths` whose expansion lists it gives it: that directory as `paths` spells
    it, then the names below it in their own letter case. When no directory's
    expansion lists it, it is spelled as the first path spells it. Two paths
    name one file when they are equal once made absolute, with `.` and `..`
    folded, and, on Windows, without regard to letter case. No file is
    opened or looked up to decide it, so a file reached through a link is
    listed under each of its paths, which are different image names in a
    workspace.
    """
    if numbers and not isinstance(numbers, set):
        numbers = set(numbers)

    def key(path: Path) -> str:
        return os.path.normcase(os.path.abspath(path))

    # Each file at its first place, and those a directory's listing gave.
    files: dict[str, Path] = {}
    listed: set[str] = set()
    drawings: set[str] = set()
    # The nested workspace of each file left to one.
    nested: dict[str, Path] = {}

    for path_item in paths:
        path = Path(path_item)

        if path.is_dir():
            # Recursively iterate over directory contents
            try:
                dir_contents = [
                    p
                    for p in path.rglob("*")
                    if p.is_file() and not under_mipmap_directory(p, path)
                ]

                # Filter by extension if needed
                if extensions:
                    dir_contents = [
                        p for p in dir_contents if has_extension(p, extensions)
                    ]

                # Filter by number if needed
                if numbers:
                    dir_contents = [
                        p for p in dir_contents if number_from_filename(p) in numbers
                    ]

                nested_workspace = nested_workspace_finder(path)
                for p in dir_contents:
                    k = key(p)
                    drawing = is_sift_drawing_file_name(p)
                    if (workspace := nested_workspace(p)) is not None:
                        if not drawing:
                            nested.setdefault(k, workspace)
                    elif drawing:
                        drawings.add(k)
                    elif k not in listed:
                        listed.add(k)
                        # A key already there keeps its place in the dict.
                        files[k] = p
            except OSError:
                # Handle permission errors or other OS errors gracefully
                continue
        else:
            # It's a file (or doesn't exist, but we treat as file path)
            if numbers and number_from_filename(path) not in numbers:
                continue
            files.setdefault(key(path), path)

    left_out = LeftOut.of_nested(
        (workspace for k, workspace in nested.items() if k not in files),
        drawings=len(drawings - files.keys()),
    )
    return FoundFiles(list(files.values()), left_out)


def group_by_directory(
    paths: Iterable[str | Path],
) -> dict[tuple[str, ...], list[Path]]:
    r"""Group file paths by the directory that holds them, in input order.

    Each key is the parts of the directory's path relative to the deepest
    directory holding every file; the files in that deepest directory itself
    have the key `()`. Files on different Windows drives or network shares
    share no directory, so each key is then the directory's whole path: its
    first part is the drive letter, `("C", "photos")`, or its first three are
    `UNC`, the server and the share, `("UNC", "nas", "data", "photos")`. Every
    part of a key can be a directory name.

    On Windows two spellings of a directory that differ in letter case, or in
    a leading `\\?\` or `\\.\`, are one directory, keyed by the first.
    """
    paths = [Path(p) for p in paths]
    # `abspath` also folds `..`, so `a/../b` and `b` are one directory.
    parents = [Path(_without_device_prefix(os.path.abspath(p))).parent for p in paths]
    try:
        common = Path(os.path.commonpath(parents)) if parents else None
    except ValueError:
        # Files on different drives share no directory.
        common = None
    groups: dict[tuple[str, ...], list[Path]] = {}
    keys: dict[str, tuple[str, ...]] = {}
    for path, parent in zip(paths, parents):
        if common is not None:
            parts = parent.relative_to(common).parts
        else:
            below = parent.relative_to(parent.anchor).parts
            parts = (*_drive_parts(parent.drive), *below)
        key = keys.setdefault(os.path.normcase(parent), parts)
        groups.setdefault(key, []).append(path)
    return groups


def _without_device_prefix(path: str) -> str:
    r"""An absolute Windows path on a drive letter or a share without the
    `\\?\` or `\\.\` it may start with, and any other path as it is."""
    if match := re.match(r"\\\\[?.]\\UNC\\", path, re.IGNORECASE):
        return "\\\\" + path[match.end() :]
    return re.sub(r"^\\\\[?.]\\(?=[A-Za-z]:\\)", "", path)


def _drive_parts(drive: str) -> tuple[str, ...]:
    r"""The parts that stand for a Windows drive in a key of `group_by_directory`.

    `C:` gives `C`, the share `\\nas\data` gives `UNC`, `nas` and `data`, and a
    volume named by its GUID, `\\?\Volume{…}`, gives `Volume{…}`.
    """
    names = [part for part in drive.split("\\") if part not in ("", "?", ".")]
    if len(names) == 1:
        return (names[0].rstrip(":"),)
    return ("UNC", *names)


def picture_paths(
    image_names: Iterable[str], file_name: Callable[[str], str]
) -> dict[str, PurePosixPath]:
    """Where a command puts the picture it draws of each image, relative to its
    output directory, by image name.

    An image's directory below the deepest directory that holds every image is
    kept. The file is ``file_name(stem)``, such as ``<stem>.png``. In a directory
    where that gives two images one name, compared without regard to letter
    case, it is ``file_name`` of the whole file name for every image. Directories
    whose names differ only in letter case count as one directory here.

    So two images have different paths, except that paths can differ only in
    letter case when the image names do.
    """
    images = {name: PurePosixPath(name) for name in image_names}
    if not images:
        return {}
    common = posixpath.commonpath([str(path.parent) for path in images.values()])
    by_directory: dict[str, dict[str, PurePosixPath]] = {}
    for name, path in images.items():
        by_directory.setdefault(str(path.parent).casefold(), {})[name] = path

    files: dict[str, str] = {}
    for members in by_directory.values():
        named = {name: file_name(path.stem) for name, path in members.items()}
        if not _all_different(named.values()):
            named = {name: file_name(path.name) for name, path in members.items()}
        files.update(named)
    return {
        name: path.parent.relative_to(common) / files[name]
        for name, path in images.items()
    }


def flat_picture_paths(
    image_names: Iterable[str], file_name: Callable[[str], str]
) -> dict[str, PurePosixPath]:
    """As `picture_paths`, with every picture in the output directory itself
    where that gives each image a name of its own.

    The file is then `file_name` of the image name without its extension and
    with ``__`` for each ``/``. When two images would share a file, compared
    without regard to letter case, all have the paths of `picture_paths`.
    """
    image_names = list(image_names)
    flat = {
        name: PurePosixPath(
            file_name(str(PurePosixPath(name).with_suffix("")).replace("/", "__"))
        )
        for name in image_names
    }
    if _all_different(map(str, flat.values())):
        return flat
    return picture_paths(image_names, file_name)


def _all_different(names: Iterable[str]) -> bool:
    """Whether no two of `names` are equal without regard to letter case."""
    names = [name.casefold() for name in names]
    return len(set(names)) == len(names)


def normalize_workspace_path(relative_path: str | Path) -> str:
    """
    Validate and normalize a relative path for use within a workspace.

    This function ensures that a path is:
    1. Relative (not absolute)
    2. Uses POSIX separators (forward slashes)
    3. Does not escape the workspace using ".."

    Args:
        relative_path: A path that should be relative to a workspace

    Returns:
        Normalized path string with POSIX separators

    Raises:
        ValueError: If the path is absolute or attempts to escape the workspace

    Examples:
        >>> normalize_workspace_path("images/img001.jpg")
        'images/img001.jpg'

        >>> normalize_workspace_path("images/../img001.jpg")
        'img001.jpg'

        >>> normalize_workspace_path("../outside/file.jpg")
        Traceback (most recent call last):
        ...
        ValueError: Path cannot escape workspace directory. Got path with leading '..': ../outside/file.jpg
    """
    path_str = str(relative_path)

    # 1. Check that the path is relative, not absolute
    # This catches:
    # - Unix absolute paths: "/home/user/file"
    # - Windows absolute paths: "C:\\path\\to\\file"
    # - Windows UNC paths: "\\\\server\\share\\file"
    # - Windows partial relative paths: "D:file\\path" (drive letter without backslash)

    # Check for Unix/POSIX absolute paths using posixpath for cross-platform validation
    if posixpath.isabs(path_str):
        raise ValueError(
            f"Path must be relative to workspace, not absolute. Got: {path_str}"
        )

    # Check for Windows absolute paths using ntpath for cross-platform validation
    # This catches: "C:\path" and "\\server\share" (UNC)
    if ntpath.isabs(path_str):
        raise ValueError(
            f"Path must be relative to workspace, not absolute. Got: {path_str}"
        )

    # Check for Windows paths starting with backslash (absolute from current drive root)
    # These are like "\home\path" which are absolute on Windows but not caught by ntpath.isabs
    # on all platforms
    if path_str.startswith("\\"):
        raise ValueError(
            f"Path must be relative to workspace, not absolute. Got: {path_str}"
        )

    # Check for Windows drive-relative paths like "D:file"
    # These are not considered absolute by ntpath but are platform-specific and problematic
    # They refer to the current directory on a specific drive, which is ambiguous
    if len(path_str) >= 2 and path_str[1] == ":" and not ntpath.isabs(path_str):
        raise ValueError(
            f"Path must be relative to workspace, not a Windows drive path. "
            f"Got: {path_str}"
        )

    # 2. Convert Windows path separators to POSIX
    # Replace all backslashes with forward slashes
    path_str = path_str.replace("\\", "/")

    # 3. Normalize the relative path by collapsing ".." and "."
    # We manually process the path to collapse ".." while preserving POSIX separators

    # Split the path and process components
    parts = path_str.split("/")
    normalized_parts = []

    for part in parts:
        if part == "..":
            # Try to go up one level
            # Only pop if we have a real directory to go up from (not another '..')
            if normalized_parts and normalized_parts[-1] != "..":
                normalized_parts.pop()
            else:
                # Can't resolve this '..', keep it (it means escaping the workspace)
                normalized_parts.append(part)
        elif part == "." or part == "":
            # Skip "." and empty parts (from double slashes)
            continue
        else:
            normalized_parts.append(part)

    # Reconstruct the path
    normalized = "/".join(normalized_parts)

    # 4. Validate that the path does not start with ".."
    # After normpath, any remaining ".." at the start means the path escapes the workspace
    if normalized.startswith(".."):
        raise ValueError(
            f"Path cannot escape workspace directory. "
            f"Got path with leading '..': {normalized}\n"
            f"Original path: {relative_path}"
        )

    # Also check for ".." after a slash (shouldn't happen after normalization, but be safe)
    if "/.." in normalized:
        raise ValueError(
            f"Path cannot escape workspace directory. "
            f"Got path with internal '..': {normalized}\n"
            f"Original path: {relative_path}"
        )

    # 5. Return the normalized and validated result
    return normalized
