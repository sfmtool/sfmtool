# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks that a command's output directory holds nothing the command could replace.

A command that writes several files into a directory calls one of these before
it writes anything. A directory that is missing or empty holds nothing to
replace, whichever way its path is spelled (a link, another letter case), so the
checks look at what a directory holds. ``require_files_absent`` compares files
only to mark an input in its message, and resolves the path first, since on Linux
``new/../out`` is missing while ``new`` is.

No check looks for the mark of an earlier output, to replace that alone: an
interrupted run may not have written the mark, and a finished output does not
tell which files were added or changed since.
"""

import os
from collections.abc import Sequence
from pathlib import Path

_A_FILE = "is a file, or is below one"


def is_below_a_file(path: Path) -> bool:
    """Whether the nearest parent of ``path`` that exists is not a directory, so
    that nothing can be made at ``path``."""
    parents = Path(path).absolute().parents
    nearest = next((p for p in parents if os.path.exists(p)), None)
    return nearest is not None and not nearest.is_dir()


def _held_names(directory: Path, limit: int) -> str:
    """The first ``limit`` names in ``directory``, a subdirectory's with a
    ``/`` after it, and how many more there are; empty when the directory is
    missing or empty. Raises ``NotADirectoryError`` when it is a file or below
    one."""
    try:
        with os.scandir(directory) as entries:
            names = sorted(e.name + "/" if e.is_dir() else e.name for e in entries)
    except NotADirectoryError, PermissionError:
        raise
    except OSError:
        # Missing, or a name no directory can have, such as one with a `*` on
        # Windows, which fails when it is created.
        if os.path.exists(directory):
            raise
        # Windows says that a path below a file is missing.
        if is_below_a_file(directory):
            raise NotADirectoryError(f"{directory} is below a file") from None
        return ""
    held = ", ".join(names[:limit])
    if len(names) > limit:
        held += f" and {len(names) - limit} more"
    return held


def output_directory_problem(directory: Path) -> str | None:
    """Why ``directory`` is not a new or empty directory, to follow its path in
    a message, or ``None`` when it is missing or an empty directory."""
    try:
        held = _held_names(directory, 3)
    except NotADirectoryError:
        return _A_FILE
    return f"is not empty: it holds {held}" if held else None


def require_new_or_empty_directory(
    output_dir: Path, *, command: str, argument: str
) -> None:
    """Raise ``ValueError`` when ``output_dir`` exists and holds anything.

    For a command whose every file goes into ``output_dir``. ``command`` names
    it in the message, and ``argument`` says how another directory is given to
    it, such as ``with -o``.
    """
    problem = output_directory_problem(output_dir)
    if problem is None:
        return
    message = f"The output directory {output_dir} {problem}. Nothing was written. "
    if not output_dir.is_dir():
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
    if output_directory_problem(output_dir) == _A_FILE:
        raise ValueError(
            f"The output directory {output_dir} {_A_FILE}. Nothing was written. "
            "Give another directory with -o."
        )
    in_the_way = []
    for name in sensor_names:
        try:
            held = _held_names(output_dir / name, 1)
        except NotADirectoryError:
            in_the_way.append(f"{name} (a file)")
            continue
        if held:
            in_the_way.append(f"{name}/ (with {held})")
    # `lexists`, so that a link whose target is missing counts too.
    if os.path.lexists(output_dir / camrig_name):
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
    # A `..` after a directory that is missing: the path does not exist until
    # the command makes that directory, and then names one that may hold files.
    directory = Path(output_dir).resolve()
    if is_below_a_file(directory / "x"):
        raise ValueError(
            f"The output directory {output_dir} {_A_FILE}. Nothing was written. "
            f"Give another directory {argument}."
        )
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
