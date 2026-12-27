# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Puts a finished COLMAP database at the path a person named.

SQLite writes files of its own beside a database while it is open, and the
builders in :mod:`db_setup` fix the name ``database.db``. So a database for a
named path is built in a temporary directory beside it and moved when it is
complete, which leaves every other file of the directory alone.
"""

import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .._output_directory import is_below_a_file

# What SQLite adds to a database's name for the files it keeps beside it.
_SQLITE_SUFFIXES = ("-wal", "-shm", "-journal")


def require_writable_database_path(output_db_path: Path) -> None:
    """Raise ``ValueError`` when no database can be put at ``output_db_path``.

    That is when it is a directory or below a file, or when one of SQLite's own
    files of a database of that name is there: another program has that database
    open, did not close it, or opened it read-only. SQLite would apply the
    changes in a ``-wal`` or ``-journal`` file to the new database, and delete a
    ``-shm`` file. A database at the path itself may be replaced.
    """
    if is_below_a_file(output_db_path):
        raise ValueError(
            f"The output database {output_db_path} is below a file. Nothing was "
            "written. Give another output path."
        )
    if output_db_path.is_dir():
        raise ValueError(
            f"The output database {output_db_path} is a directory. Nothing was "
            "written. Give the path of a file."
        )
    beside = [f"{output_db_path.name}{suffix}" for suffix in _SQLITE_SUFFIXES]
    held = [n for n in beside if os.path.lexists(output_db_path.with_name(n))]
    if held:
        raise ValueError(
            f"The directory of the output database {output_db_path} holds "
            f"{', '.join(held)}, which SQLite keeps beside a database that is "
            "open, was not closed or was opened read-only, and which can hold "
            "changes to it. Nothing was written. Close the program that uses the "
            "database, or give another output path. If no program does and "
            f"{output_db_path.name} holds nothing you need, delete it and what is "
            "listed."
        )


@contextmanager
def database_for_output(output_db_path: Path) -> Iterator[Path]:
    """Give the path of a ``database.db`` to build, in a temporary directory of
    its own beside ``output_db_path``, and move it to ``output_db_path`` when
    the block ends.

    The parent directories of ``output_db_path`` are made when missing. When
    the block raises, a database already at ``output_db_path`` is as it was, and
    the temporary directory and the parent directories made are removed. Raises
    as :func:`require_writable_database_path` does, before the block and again
    before the move.
    """
    require_writable_database_path(output_db_path)
    parent = output_db_path.parent
    missing = [p for p in (parent, *parent.parents) if not p.exists()]
    # Not `tempfile`: on Windows its directories, and so the files made in them,
    # are readable only by the user, which a moved file would keep.
    build_dir = parent / f".to-colmap-db-{uuid.uuid4().hex}"
    done = False
    try:
        build_dir.mkdir(parents=True)
        db_path = build_dir / "database.db"
        yield db_path
        require_writable_database_path(output_db_path)
        try:
            os.replace(db_path, output_db_path)
        except PermissionError as e:
            raise PermissionError(
                f"Could not write {output_db_path}: {e.strerror}. A database "
                "already there is unchanged; it may be open in another program."
            ) from e
        done = True
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
        if build_dir.exists():
            print(f"Could not delete the temporary directory {build_dir}")
        elif not done:
            for directory in missing:
                try:
                    directory.rmdir()
                except OSError:
                    break
