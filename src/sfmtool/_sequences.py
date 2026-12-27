# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Numbered sequences among image files and image names.

A numbered sequence is at least three images of one directory whose file names
differ only in the number that ends the name, padded with zeros to one width.
Frames with the same number, or the same file name, in two
directories belong to two sequences.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from ._filenames import group_by_directory
from ._path_summary import PathFormat, summarize_paths_by_sequence

__all__ = [
    "NumberedSequence",
    "list_images",
    "sequences_of_files",
    "sequences_of_names",
    "skipped_images_message",
]

# The fewest images that make a sequence.
_MIN_SEQUENCE_IMAGES = 3

# How many images a message lists before it says how many more there are.
_MAX_LISTED_IMAGES = 5


@dataclass(frozen=True)
class NumberedSequence[T]:
    """One numbered sequence of images."""

    pattern: str
    """The directory and the printf pattern of the file names, separated by
    `/`, such as `walk1/frame_%06d.jpg`. No two sequences share one."""

    name: str
    """The pattern up to the number, without underscores at its end, such as
    `walk1/frame`. A sequence has its whole pattern as its name instead when,
    without regard to letter case, that shorter name is also the one of another
    sequence of its directory or is the pattern of one. So no two sequences
    share a name, and a name can start the names of its sequence's output
    files."""

    images: dict[int, T]
    """Each image by its frame number, in ascending order: its path from
    `sequences_of_files`, its name from `sequences_of_names`."""


def sequences_of_names(
    names: Iterable[str],
) -> tuple[list[NumberedSequence[str]], list[str]]:
    """Find the numbered sequences among image names written with `/`.

    Returns the sequences in order of their patterns, and the names that are in
    none, sorted.
    """
    outside = set(names)
    sequences = []
    for summary in summarize_paths_by_sequence(
        list(outside), path_format=PathFormat.POSIX
    ):
        # Names padded to different widths are split into one summary for each
        # width, which can leave a pattern with one or two images.
        if len(summary.index_set) < _MIN_SEQUENCE_IMAGES:
            continue
        prefix, padding, suffix = _split_pattern(summary.path)
        images = {
            number: f"{prefix}{number:0{padding}d}{suffix}"
            for number in sorted(summary.index_set)
        }
        # The pattern gives back the names it was made from, with two
        # exceptions, whose images stay outside: a number in digits other than
        # 0-9, and a file name with a `%d` of its own after the number, such as
        # `a_01.%d.jpg`, since `_split_pattern` takes the last field.
        if not outside.issuperset(images.values()):
            continue
        outside.difference_update(images.values())
        sequences.append(NumberedSequence(summary.path, prefix.rstrip("_"), images))
    return _with_distinct_names(sequences), sorted(outside)


def sequences_of_files(
    paths: Iterable[Path],
) -> tuple[list[NumberedSequence[Path]], list[str]]:
    """Find the numbered sequences among image files, each directory on its own.

    A directory is written relative to the deepest directory that holds every
    file, as `group_by_directory` gives it, so the patterns of files that are
    all in one directory are file names alone.

    Returns the sequences in order of their directories and then their
    patterns, and the files that are in none, written the same way and in the
    same order.
    """
    sequences = []
    outside = []
    for dir_parts, dir_paths in sorted(group_by_directory(paths).items()):
        name_to_path = {path.name: path for path in dir_paths}
        directory = "".join(f"{part}/" for part in dir_parts)
        found, rest = sequences_of_names(name_to_path)
        sequences.extend(
            NumberedSequence(
                directory + seq.pattern,
                directory + seq.name,
                {number: name_to_path[name] for number, name in seq.images.items()},
            )
            for seq in found
        )
        outside.extend(directory + name for name in rest)
    return sequences, outside


def list_images(names: list[str]) -> str:
    """The first few of `names`, and how many more there are, for a message."""
    listed = ", ".join(names[:_MAX_LISTED_IMAGES])
    if len(names) > _MAX_LISTED_IMAGES:
        listed += f" and {len(names) - _MAX_LISTED_IMAGES} more"
    return listed


def skipped_images_message(names: list[str]) -> str:
    """The line `sfm motion` prints for the images it analyzes in no sequence."""
    return (
        f"Skipping {len(names)} {'image' if len(names) == 1 else 'images'} in no "
        f"numbered sequence of at least three images: {list_images(names)}"
    )


def _with_distinct_names[T](
    sequences: list[NumberedSequence[T]],
) -> list[NumberedSequence[T]]:
    """Give each sequence whose name does not identify it its pattern as its name.

    A name is kept only when, without regard to letter case, no other sequence
    has it and it is no sequence's pattern, which it can be when a file name
    holds a `%02d` of its own. The names kept then differ from each other and
    from every pattern, and no two patterns are the same.
    """
    counts = Counter(seq.name.casefold() for seq in sequences)
    patterns = {seq.pattern.casefold() for seq in sequences}

    def identifies(name: str) -> bool:
        return counts[name.casefold()] == 1 and name.casefold() not in patterns

    return [
        seq if identifies(seq.name) else replace(seq, name=seq.pattern)
        for seq in sequences
    ]


def _split_pattern(pattern: str) -> tuple[str, int, str]:
    """Split a printf pattern from `summarize_paths_by_sequence`, such as
    `frame_%06d.jpg`, into its prefix, zero padding (0 for `%d`) and suffix.

    The number is the last `%d` or `%0Nd` in the pattern; a `%` earlier in it
    is part of the file name.
    """
    match = list(re.finditer(r"%(?:0(\d+))?d", pattern))[-1]
    padding = int(match.group(1)) if match.group(1) else 0
    return pattern[: match.start()], padding, pattern[match.end() :]
