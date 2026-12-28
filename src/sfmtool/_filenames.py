# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import functools
import ntpath
import os
import posixpath
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

from .workspace import number_from_filename, search_boundary_of

__all__ = [
    "FoundFiles",
    "LeftOut",
    "expand_paths",
    "find_files",
    "group_by_directory",
    "search_boundary_finder",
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


def search_boundary_finder(
    searched: Path,
) -> Callable[[Path], tuple[Path, str] | None]:
    """A function that gives the directory for which a search of the directory
    `searched` leaves out a file it found, with the reason, or None when it
    takes the file: `sfmtool.workspace.search_boundary_of`, asked once per
    directory."""

    @functools.cache
    def of_directory(directory: Path) -> tuple[Path, str] | None:
        return search_boundary_of(directory, searched)

    return lambda file: of_directory(file.parent)


class LeftOut(Counter[tuple[str | Path, str]]):
    """How many image files a search found and did not take, for each directory
    it left them out for: a count by `(directory, reason)`, as
    `sfmtool.workspace.search_boundary_of` gives them."""

    def _message(self, start: str) -> str:
        directories = sorted(self.items(), key=lambda item: (-item[1], str(item[0][0])))
        parts = [f"{n} in {where} ({why})" for (where, why), n in directories[:3]]
        if rest := directories[3:]:
            parts.append(f"{sum(n for _, n in rest)} in {len(rest)} more")
        return f"{start}: {', '.join(parts)}. To use a directory's images, name it."

    def line(self) -> str:
        """The line a command prints about the files left out."""
        return self._message(f"Left out {self.total()} image(s)")

    def nothing_else_message(self, where: str) -> str:
        """The error for a search that found no image but these. `where` says
        what they are of, such as `in the provided directories`."""
        return self._message(f"The {self.total()} image file(s) {where} are left out")


@dataclass(frozen=True)
class FoundFiles:
    """The files a search found, and what it left out of them."""

    paths: list[Path]
    left_out: LeftOut = field(default_factory=LeftOut)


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

    A directory's expansion also leaves out the files of the nested workspaces
    and marked directories below it (`sfmtool.workspace.search_boundary_of`),
    and the result counts them, each once. A directory in `paths` is searched
    even when it is such a directory or in one, and a file that `paths` names
    is kept.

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
    # The directory each file left out is left out for, and why.
    left_out: dict[str, tuple[Path, str]] = {}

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

                boundary_of = search_boundary_finder(path)
                for p in dir_contents:
                    k = key(p)
                    if (boundary := boundary_of(p)) is not None:
                        left_out.setdefault(k, boundary)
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

    return FoundFiles(
        list(files.values()),
        LeftOut(boundary for k, boundary in left_out.items() if k not in files),
    )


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
