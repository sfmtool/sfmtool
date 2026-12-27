# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`photograph_cache_lines`, the lines `sfm cluster-patches`,
`sfm embed-patches`, `sfm xform` and the strips of `sfm compare` and
`sfm inspect` print after their reads.

The cache is a stand-in that answers `stats`, so no photograph is read; the
commands' own tests read real ones through a small budget."""

from sfmtool._photograph_cache_report import photograph_cache_lines


class _Cache:
    """A cache that was asked for a photograph ``asked`` times and decoded
    ``photographs`` whole, ``decodes`` times in all."""

    def __init__(self, asked: int, photographs: int, decodes: int):
        self._stats = {
            "hits": asked - decodes,
            "misses": decodes,
            "decodes": decodes,
            "photographs_decoded": photographs,
            "mipmaps_made": 0,
            "budget_bytes": 2**30,
        }

    def stats(self) -> dict:
        return self._stats


def test_no_second_line_when_each_photograph_is_decoded_once():
    assert photograph_cache_lines(_Cache(2, 2, 2)) == [
        "Photographs: 2 whole decodes, 0 mipmaps made, cache budget 1.0 GiB"
    ]


def test_a_line_counts_the_photographs_decoded_more_than_once():
    lines = photograph_cache_lines(_Cache(9, 2, 5))

    assert lines[1] == (
        "The cache decoded 2 photographs whole 5 times, since their tiles are "
        "more than its budget."
    )


def test_a_cache_that_decoded_nothing_has_a_line_where_it_was_asked():
    """As one whose photographs are all out of core is."""
    (line,) = photograph_cache_lines(_Cache(3, 0, 0))
    assert line.startswith("Photographs: 0 whole decodes")
    assert photograph_cache_lines(_Cache(0, 0, 0)) == []
