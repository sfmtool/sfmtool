# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks of the output path a person gives a command, most made before it does any work.

``output_file_problem`` and ``output_directory_path_problem`` say why nothing can
be written at a path. The others are for a command that writes several files into
a directory, and check that it holds nothing the command could replace. A
directory that is missing or empty holds nothing to replace, whichever way its
path is spelled (a link, another letter case), so they look at what a directory
holds. ``require_files_absent`` compares files only to mark an input in its
message. ``WrittenFiles`` is used while a command writes, to keep it from
replacing a file of its own.

Each check resolves the path first: on Linux ``new/../out`` is missing while
``new`` is, until the command makes ``new``, and then names ``out``. A link at an
output file's own path is not followed. Messages show the path as it was given.

No check looks for the mark of an earlier output, to replace that alone: an
interrupted run may not have written the mark, and a finished output does not
tell which files were added or changed since. ``NOT_PHOTOGRAPHS_MARKER`` is
another mark: it says that the images of a directory are not photographs, not
which files a command wrote.
"""

import errno
import os
from collections.abc import Sequence
from pathlib import Path

from .workspace import NOT_PHOTOGRAPHS_MARKER

_A_FILE = "is a file or a broken link, or is below one"

_ERROR_INVALID_NAME = 123
"""The Windows error for a name with a character such as ``*``, or a too long one."""


def _nearest_parent(path: Path) -> Path | None:
    """The nearest parent of ``path`` that exists; a link to nothing does."""
    return next((p for p in path.parents if os.path.lexists(p)), None)


def _resolved(path: Path) -> Path:
    """``path`` with its parent resolved. A link at ``path`` itself stays, since a
    writer that moves a finished file into place replaces the link and leaves what
    it names alone."""
    path = Path(path)
    if path.name == "..":
        return path.resolve()
    return path.parent.resolve() / path.name


def _is_below_a_file(path: Path) -> bool:
    """Whether the nearest parent of ``path`` that exists is a file or a link to
    nothing, so that nothing can be made at ``path``."""
    # The path as given too: on Linux nothing can be made at `file/../x`, nor
    # below a link to nothing, and resolving removes both.
    parents = map(_nearest_parent, (Path(path).absolute(), _resolved(path)))
    return any(p is not None and not p.is_dir() for p in parents)


def _refused_name(path: Path) -> str | None:
    """The first name in ``path`` that the system refuses to look up, and so to
    make: one that is too long or, on Windows, has a character such as ``*``."""
    path = _resolved(path)
    nearest = _nearest_parent(path)
    if nearest is None:
        return None
    # Each beside the nearest parent: below a missing directory, Windows reports
    # any name as missing.
    for name in path.relative_to(nearest).parts:
        try:
            os.lstat(nearest / name)
        except OSError as e:
            if (
                e.errno == errno.ENAMETOOLONG
                or getattr(e, "winerror", None) == _ERROR_INVALID_NAME
            ):
                return name
    return None


def output_file_problem(path: Path) -> str | None:
    """Why no file can be put at ``path``, to follow the path in a message, or
    ``None``.

    For a command that makes the missing parents of ``path`` and replaces a file
    there. Only what is certain to fail is a problem, with the exception below, so
    ``None`` is no promise: a directory the user may not write in is not looked
    for.

    A link to a directory is a problem by choice. A writer that moves a finished
    file to ``path`` could replace such a link, but who names one means the
    directory, and would lose the link.
    """
    if _is_below_a_file(path):
        return "is below a file or a broken link"
    if name := _refused_name(path):
        return f"cannot be made: the system refuses the name {name}"
    resolved = _resolved(path)
    if resolved.is_dir():
        return "is a directory"
    # Elsewhere the directory's permissions decide whether a file is replaced. For
    # a link, Windows reads the attribute of the link, not of the file it names.
    if os.name == "nt" and resolved.is_file() and not os.access(resolved, os.W_OK):
        return "is a read-only file"
    return None


def output_directory_path_problem(path: Path) -> str | None:
    """Why no file can be put in a directory at ``path``, to follow the path in a
    message, or ``None``.

    For a command that makes the directory when it is missing and may write into
    one that holds files. What :func:`output_file_problem` says of ``None``
    holds here.
    """
    if _is_below_a_file(Path(path) / "x"):
        return _A_FILE
    if name := _refused_name(path):
        return f"cannot be made: the system refuses the name {name}"
    return None


class WrittenFiles:
    """The files one run of a command has written, so that it writes no second
    file over one of them.

    For a command whose output directory may hold files that a run replaces, and
    whose output names can differ only in letter case. The file system decides
    whether two such names are one file, since that depends on the directory and
    not only on the platform.
    """

    def __init__(self):
        self._by_name: dict[str, list[Path]] = {}

    def _same_name(self, path: Path) -> list[Path]:
        return self._by_name.setdefault(os.path.realpath(path).casefold(), [])

    def require_not_written(self, path: Path, *, what: str) -> None:
        """Raise ``ValueError`` when ``path`` is a file recorded by :meth:`add`.
        ``what`` starts the message and names the file to write."""
        if path.exists() and any(map(path.samefile, self._same_name(path))):
            raise ValueError(
                f"{what} would replace {path}, which this run wrote for an "
                "image whose name differs only in letter case"
            )

    def add(self, path: Path) -> None:
        """Record that the run wrote ``path``."""
        self._same_name(path).append(path)


def _held_names(directory: Path, limit: int) -> str:
    """The first ``limit`` names in ``directory``, a subdirectory's with a
    ``/`` after it, and how many more there are; empty when the directory is
    missing or empty. Raises ``NotADirectoryError`` when it is a file or a link
    to nothing, or below one."""
    if _is_below_a_file(directory / "x"):
        raise NotADirectoryError(f"{directory} {_A_FILE}")
    directory = Path(directory).resolve()
    try:
        with os.scandir(directory) as entries:
            names = sorted(e.name + "/" if e.is_dir() else e.name for e in entries)
    except PermissionError:
        raise
    except OSError:
        # Missing, or a name no directory can have, such as one with a `*` on
        # Windows, which fails when it is created.
        if os.path.exists(directory):
            raise
        return ""
    held = ", ".join(names[:limit])
    if len(names) > limit:
        held += f" and {len(names) - limit} more"
    return held


def new_directory_problem(directory: Path) -> str | None:
    """Why ``directory`` is not a new or empty directory, to follow its path in
    a message, or ``None`` when it is missing or an empty directory."""
    try:
        held = _held_names(directory, 3)
    except NotADirectoryError:
        return _A_FILE
    return f"is not empty: it holds {held}" if held else None


def picture_directory_problem(directory: Path) -> str | None:
    """Why a command that marks the directory of its pictures cannot write them
    into ``directory``, to follow its path in a message, or ``None`` when it is
    missing, empty or already marked.

    The mark keeps every image in the directory out of the searches for
    photographs, so it is not put where there are other files.
    """
    if (Path(directory) / NOT_PHOTOGRAPHS_MARKER).exists():
        return None
    problem = new_directory_problem(directory)
    if problem is None or problem == _A_FILE:
        return problem
    return (
        f"{problem}, and no {NOT_PHOTOGRAPHS_MARKER}. That file marks a directory "
        "of pictures, which searches for photographs leave out. Give a new or empty "
        "directory or, if this one holds no photograph, put an empty file of that "
        "name in it"
    )


def make_picture_directory(directory: Path) -> None:
    """Make ``directory`` and mark it as one whose images are not photographs.

    For a command that fills a directory with pictures made from photographs, to
    be called before it writes the first one. Raises ``ValueError`` and changes
    nothing when :func:`picture_directory_problem` gives a problem.
    """
    if problem := picture_directory_problem(directory):
        raise ValueError(f"{directory} {problem}. Nothing was written.")
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / NOT_PHOTOGRAPHS_MARKER
    if not marker.exists():
        marker.write_text(
            "The images in this directory and below it are not photographs.\n"
            "sfmtool leaves them out when it searches a directory above this one.\n"
        )


def require_new_or_empty_directory(
    output_dir: Path, *, command: str, argument: str
) -> None:
    """Raise ``ValueError`` when ``output_dir`` exists and holds anything.

    For a command whose every file goes into ``output_dir``. ``command`` names
    it in the message, and ``argument`` says how another directory is given to
    it, such as ``with -o``.
    """
    problem = new_directory_problem(output_dir)
    if problem is None:
        return
    message = f"The output directory {output_dir} {problem}. Nothing was written. "
    if problem == _A_FILE:
        raise ValueError(message + f"Give a new or empty directory {argument}.")
    raise ValueError(
        message + f"{command} writes only to a new or empty directory, so that it "
        f"replaces no file. Give another directory {argument} or, if this one is the "
        "output of an earlier or interrupted run and holds nothing you need, delete "
        "it first."
    )


def require_no_rig_output(
    output_dir: Path, sensor_names: Sequence[str], camrig_name: str, *, command: str
) -> None:
    """Raise ``ValueError`` when ``output_dir`` holds something where a rig's
    images or its ``.camrig`` file go.

    For a command that writes each sensor's images into
    ``output_dir/<sensor name>/`` and the rig into ``output_dir/<camrig_name>``.
    ``output_dir`` is often a workspace root, so it may hold other files; each
    sensor directory must be missing or empty, and the ``.camrig`` file must not
    exist. The message lists everything in the way, so that deleting what it
    lists is enough.
    """
    if new_directory_problem(output_dir) == _A_FILE:
        raise ValueError(
            f"The output directory {output_dir} {_A_FILE}. Nothing was written. "
            "Give another directory with -o."
        )
    in_the_way = []
    for name in sensor_names:
        try:
            held = _held_names(output_dir / name, 1)
        except NotADirectoryError:
            in_the_way.append(f"{name} (not a directory)")
            continue
        if held:
            in_the_way.append(f"{name}/ (with {held})")
    # `lexists`, so that a link whose target is missing counts too.
    if os.path.lexists(Path(output_dir).resolve() / camrig_name):
        in_the_way.append(camrig_name)
    if in_the_way:
        raise ValueError(
            f"The output directory {output_dir} already holds "
            f"{', '.join(in_the_way)}. Nothing was written. {command} replaces no "
            f"file: it writes {camrig_name} only where there is none, and images "
            "only to new or empty directories. Give another directory with -o or, "
            "if what is listed is the output of an earlier or interrupted run and "
            "holds nothing you need, delete it first."
        )


def require_files_absent(
    output_dir: Path,
    names: Sequence[str],
    *,
    command: str,
    argument: str,
    inputs: Sequence[Path] = (),
) -> None:
    """Raise ``ValueError`` when ``output_dir`` holds an entry of one of ``names``.

    For a command that writes files of names a person can work out into a
    directory that may hold other files. The message lists every name in the
    way. ``inputs`` are the files the command reads: one of them that is in the
    way is marked as an input, and the message then does not say to delete what
    it lists. ``command`` and ``argument`` are as for
    ``require_new_or_empty_directory``.
    """
    if _is_below_a_file(Path(output_dir) / "x"):
        raise ValueError(
            f"The output directory {output_dir} {_A_FILE}. Nothing was written. "
            f"Give another directory {argument}."
        )
    directory = Path(output_dir).resolve()
    # `lexists`, so that a link whose target is missing counts too.
    held = [name for name in names if os.path.lexists(directory / name)]
    if not held:
        return
    held_inputs = {
        name
        for name in held
        if os.path.exists(directory / name)
        and any(os.path.samefile(directory / name, path) for path in inputs)
    }
    listed = ", ".join(f"{n} (an input)" if n in held_inputs else n for n in held)
    message = (
        f"The output directory {output_dir} already holds {listed}. Nothing was "
        f"written. {command} replaces no file. Give another directory {argument}"
    )
    if held_inputs:
        raise ValueError(message + ".")
    raise ValueError(
        message + " or, if what is listed is the output of an earlier or "
        "interrupted run and holds nothing you need, delete it first."
    )
