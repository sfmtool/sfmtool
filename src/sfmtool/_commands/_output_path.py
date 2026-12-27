# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The Click types of an output path, which refuse one that cannot be written.

A command that works for a long time before it writes gives its output option or
argument one of these types, so that a path that is certain to fail is a usage
error before the command does anything, rather than the loss of its result.
"""

from pathlib import Path

import click

from .._output_directory import output_directory_path_problem, output_file_problem


class OutputFile(click.Path):
    """The path of a file to write, whose missing parents can be made. A file
    there is accepted; whether it may be replaced is the command's to say."""

    def __init__(self):
        super().__init__()
        self.name = "file"

    def convert(self, value, param, ctx):
        path = super().convert(value, param, ctx)
        problem = output_file_problem(Path(path))
        if problem is not None:
            self.fail(f"{path} {problem}. Nothing was written.", param, ctx)
        return path


class OutputDirectory(click.Path):
    """The path of a directory to write files into, made when missing. One that
    holds files is accepted."""

    def __init__(self):
        super().__init__()
        self.name = "directory"

    def convert(self, value, param, ctx):
        path = super().convert(value, param, ctx)
        problem = output_directory_path_problem(Path(path))
        if problem is not None:
            self.fail(f"{path} {problem}. Nothing was written.", param, ctx)
        return path
