# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Numbered sequences among image files and image names.

A numbered sequence is at least three images of one directory whose file names
differ only in the number that ends the name, as `summarize_paths_by_sequence`
finds them. Frames with the same number, or the same file name, in two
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
    `walk1/frame`. Sequences of one directory that would share a name, compared
    without regard to letter case, each have their whole pattern as their name
    instead, so a name identifies its sequence and can start the names of its
    output files."""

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
        if not summary.index_set:
            continue
        prefix, padding, suffix = _split_pattern(summary.path)
        images = {
            number: f"{prefix}{number:0{padding}d}{suffix}"
            for number in sorted(summary.index_set)
        }
        # The pattern gives back the names it was made from, except for numbers
        # in digits other than 0-9, whose images stay outside.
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
    """Name each sequence that shares its name with another by its pattern.

    A pattern holds the `%` of its number where a name taken from another
    pattern ends before it, so the new names are distinct from the rest.
    """
    counts = Counter(seq.name.casefold() for seq in sequences)
    return [
        replace(seq, name=seq.pattern) if counts[seq.name.casefold()] > 1 else seq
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
