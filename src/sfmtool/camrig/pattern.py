# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Expand `.camrig` image patterns against the filesystem.

A `.camrig` sensor image pattern is a relative forward-slash path that may
contain frame fields (`%d`, `%0Nd`), the `%%` escape, and glob wildcards
(`*`, `**`) — see `specs/formats/camrig-file-format.md`. Both `sfm camrig
create` (matching the images a new rig describes) and `sfm solve` (matching
the images a discovered rig covers) need to expand a pattern against the
filesystem.

The pattern *grammar* — what counts as a frame field, how `*` / `**` map — is
owned by the `sfmtool-camrig-format` Rust crate. This module only walks the
filesystem and delegates every per-path decision to the `camrig_pattern_*`
PyO3 bindings, so the grammar has exactly one implementation.

Matching is a two-pass operation: a pattern is globbed *loosely* (every frame
field widened to `*`) so `pathlib.glob` can enumerate candidates, then each
candidate is confirmed by the Rust `camrig_pattern_matches` so a frame
field matches a number only as printf writes it with that field and `*` /
`**` respect path-segment boundaries.

A pattern finds no drawing of `sfm sift --draw` by itself, and no file of a
nested workspace, one below the directory the pattern names before its first
wildcard (`sfmtool.workspace.nested_workspace_of_match`). The functions here
take `images`, the resolved paths of the files the caller already uses as
images, and match one of those whatever its name and workspace: such a file
that was named directly, or that a `.matches` file holds, is an image of the
run, and a pattern covers it like any other.
"""

import sys
from collections.abc import Collection
from pathlib import Path

from .._filenames import LeftOut, has_extension, under_mipmap_directory
from .._sfmtool.fileio import (
    camrig_pattern_frame_index,
    camrig_pattern_matches,
    camrig_pattern_matches_any_padding,
    camrig_pattern_to_glob,
)
from ..workspace import (
    PHOTOGRAPH_EXTENSIONS,
    is_sift_drawing_file_name,
    nested_workspace_of_match,
)

# `pathlib.glob` uses the OS-default case sensitivity, which is
# case-insensitive on Windows and macOS. The strict confirm must match, or it
# would reject hits the loose glob accepted. Linux globs case-sensitively.
_CASE_INSENSITIVE = sys.platform in ("win32", "darwin")


def match_pattern(
    root: Path, pattern: str, images: Collection[Path] = ()
) -> list[Path]:
    """Resolved absolute paths of the files under `root` that `pattern` matches.

    `pattern` is globbed loosely, then every hit is confirmed against the
    pattern's exact grammar by the Rust `camrig_pattern_matches` binding so a
    frame field matches a number only as printf writes it. Only files are
    returned, and a file named as a drawing of `sfm sift --draw` or in a nested
    workspace only when `images` holds it; the result is sorted.
    """
    return _match(root, pattern, images)[0]


def match_pattern_and_left_out(
    root: Path, pattern: str, images: Collection[Path] = ()
) -> tuple[list[Path], LeftOut]:
    """What `match_pattern` returns, and what it left out."""
    matches, _misses, left_out = _match(root, pattern, images)
    return matches, left_out


def match_pattern_and_padding_misses(
    root: Path, pattern: str, images: Collection[Path] = ()
) -> tuple[list[Path], list[Path]]:
    """The files under `root` that `pattern` matches, as `match_pattern`
    returns them, and the files it misses only because their number is padded
    otherwise than its frame field writes it (`cam_007.jpg` for
    `cam_%04d.jpg`), resolved and sorted the same way, from one glob.
    """
    matches, misses, _left_out = _match(root, pattern, images)
    return matches, misses


def _match(
    root: Path, pattern: str, images: Collection[Path]
) -> tuple[list[Path], list[Path], LeftOut]:
    """The files under `root` that `pattern` matches, those it misses only by
    the padding of their number, and what was left out of the matches: the
    drawings of `sfm sift --draw` and the image files of nested workspaces that
    `images` does not hold. Files under a directory named `.sfm-mipmaps` are
    never matched."""
    root = Path(root)
    matches: list[Path] = []
    misses: list[Path] = []
    drawings = 0
    # The nested workspace of each image file left to one.
    nested: list[Path] = []
    # The nested workspace each directory's files are in, looked up once.
    nested_of: dict[Path, Path | None] = {}
    for hit in root.glob(camrig_pattern_to_glob(pattern)):
        if not hit.is_file() or under_mipmap_directory(hit, root):
            continue
        rel = hit.relative_to(root).as_posix()
        path = hit.resolve()
        drawing = is_sift_drawing_file_name(path)
        if hit.parent not in nested_of:
            nested_of[hit.parent] = nested_workspace_of_match(root, pattern, rel)
        workspace = nested_of[hit.parent]
        taken = (not drawing and workspace is None) or path in images
        if camrig_pattern_matches(pattern, rel, _CASE_INSENSITIVE):
            if taken:
                matches.append(path)
            elif workspace is None:
                drawings += 1
            elif not drawing and has_extension(path, PHOTOGRAPH_EXTENSIONS):
                nested.append(workspace)
        elif taken and camrig_pattern_matches_any_padding(
            pattern, rel, _CASE_INSENSITIVE
        ):
            misses.append(path)
    left_out = LeftOut.of_nested(sorted(nested), drawings=drawings)
    return sorted(matches), sorted(misses), left_out


def match_pattern_with_frames(
    root: Path, pattern: str, images: Collection[Path] = ()
) -> list[tuple[Path, int]]:
    """`(path, frame_index)` pairs for the files under `root` that
    `match_pattern` returns.

    `pattern` is expected to carry a frame field (`%d` / `%0Nd`); the frame
    index is the integer that field captures. Multi-sensor rigs pair frames
    across sensors by this index, so every sensor pattern must yield one. A
    matched file from which no frame index can be captured raises `ValueError`
    rather than being silently dropped.
    """
    root = Path(root)
    result: list[tuple[Path, int]] = []
    for path in match_pattern(root, pattern, images):
        rel = path.relative_to(root).as_posix()
        frame = camrig_pattern_frame_index(pattern, rel, _CASE_INSENSITIVE)
        if frame is None:
            raise ValueError(
                f"pattern {pattern!r} matched {rel} but captured no frame "
                "index; a multi-sensor rig pattern must carry a frame field"
            )
        result.append((path, frame))
    return result
