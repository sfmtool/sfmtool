# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`photograph_cache_lines`, the lines `sfm cluster-patches`,
`sfm embed-patches`, `sfm xform` and the strips of `sfm compare` and
`sfm inspect` print after their reads.

The cache is a stand-in that answers `stats` and `layout`, so no photograph is
read; the commands' own tests read real ones through a small budget."""

from pathlib import Path
from types import SimpleNamespace

from sfmtool._photograph_cache_report import photograph_cache_lines


class _Cache:
    """A cache that decoded its photographs whole ``decodes`` times, those in
    ``in_core`` in core, those in ``missing`` with no file and the others out
    of core."""

    def __init__(self, decodes: int, in_core: set[Path], missing: set[Path] = set()):
        self.decodes = decodes
        self.in_core = in_core
        self.missing = missing

    def stats(self) -> dict:
        return {"decodes": self.decodes, "mipmaps_made": 0, "budget_bytes": 2**30}

    def layout(self, path):
        if Path(path) in self.missing:
            raise FileNotFoundError(path)
        return SimpleNamespace(out_of_core=Path(path) not in self.in_core)


def test_no_line_when_each_in_core_photograph_is_decoded_once(tmp_path):
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]

    lines = photograph_cache_lines(_Cache(2, set(paths)), paths)

    assert lines == [
        "Photographs: 2 whole decodes, 0 mipmaps made, cache budget 1.0 GiB"
    ]


def test_a_line_counts_the_in_core_photographs_decoded_more_than_once(tmp_path):
    """Only the in-core photographs are counted, each path once, and the line
    ends after the decodes: no setting puts them out of core."""
    a, b, c = (tmp_path / name for name in ("a.jpg", "b.jpg", "c.jpg"))

    lines = photograph_cache_lines(_Cache(5, {a, b}), [a, b, c, a])

    assert lines[1] == (
        "The cache decoded 2 photographs whole 5 times, since their tiles are "
        "more than its budget."
    )
    assert len(photograph_cache_lines(_Cache(2, {a, b}), [a, b, c])) == 1


def test_a_photograph_that_cannot_be_read_is_not_counted(tmp_path):
    """The photograph of an image that no point observes need not exist, for a
    step that reads the observed images only."""
    a, missing = tmp_path / "a.jpg", tmp_path / "missing.jpg"

    assert len(photograph_cache_lines(_Cache(1, {a}, {missing}), [a, missing])) == 1
    lines = photograph_cache_lines(_Cache(2, {a}, {missing}), [a, missing])
    assert lines[1].startswith("The cache decoded 1 photographs whole 2 times")
