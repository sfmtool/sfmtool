# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The Click types of an output path, which refuse one that cannot be written.

A command that works for a long time before it writes gives its output option or
argument one of these types, so that a path that is certain to fail is a usage
error before the command does anything, rather than the loss of its result.
"""

from pathlib import Path

import click

from .._output_directory import (
    output_directory_path_problem,
    output_file_problem,
    picture_directory_problem,
)
from .._sfmtool.fileio import image_extension_problem


class _OutputPath(click.Path):
    """A path refused when ``problem`` gives a reason. An empty value is not
    checked: each command says what it means, which for most is no path."""

    def __init__(self, name, problem):
        super().__init__()
        self.name = name
        self.problem = problem

    def convert(self, value, param, ctx):
        path = super().convert(value, param, ctx)
        if path and (problem := self.problem(Path(path))):
            self.fail(f"{path} {problem}. Nothing was written.", param, ctx)
        return path


class OutputFile(_OutputPath):
    """The path of a file to write, whose missing parents can be made. A file
    there is accepted; whether it may be replaced is the command's to say."""

    def __init__(self):
        super().__init__("file", output_file_problem)


class OutputImage(_OutputPath):
    """The path of an image to write with ``write_image_rgb``: an
    :class:`OutputFile` whose extension must also name a format it writes."""

    def __init__(self):
        super().__init__("file", _output_image_problem)


def _output_image_problem(path: Path) -> str | None:
    return output_file_problem(path) or image_extension_problem(path)


class OutputDirectory(_OutputPath):
    """The path of a directory to write files into, made when missing. One that
    holds files is accepted."""

    def __init__(self, problem=output_directory_path_problem):
        super().__init__("directory", problem)


class PictureDirectory(OutputDirectory):
    """The path of a directory to fill with pictures that are not photographs,
    which the command marks with ``make_picture_directory``: a new, empty or
    already marked one."""

    def __init__(self):
        super().__init__(
            lambda path: (
                output_directory_path_problem(path) or picture_directory_problem(path)
            )
        )
