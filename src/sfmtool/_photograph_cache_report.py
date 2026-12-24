# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The lines a command that reads photographs through a photograph cache
prints once its reads are done: `sfm cluster-patches`, `sfm embed-patches`,
the `sfm xform` steps that read photographs, and the strip montages of
`sfm compare --strips` and `sfm inspect --strips`.

See `specs/cli/image-feature/cluster-patches-command.md` § "Process" and the
out-of-core draft's open question 21.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def _in_core(cache, path: Path) -> bool:
    """Whether the photograph at ``path`` is in core; ``False`` for one that
    cannot be read, such as a missing one of an image that no point observes,
    which a step that reads only the observed images does not need."""
    try:
        return not cache.layout(path).out_of_core
    except OSError:
        return False


def photograph_cache_lines(cache, paths: Iterable[Path]) -> list[str]:
    """The `Photographs:` line of ``cache``'s whole decodes, mipmaps made and
    budget, and, when it decoded the in-core photographs among ``paths`` (the
    photographs the command read) more times than there are of them, a line
    saying so.

    A photograph decoded whole more than once had its tiles evicted while the
    command still read it: the photographs in core are more than the budget
    holds.
    """
    stats = cache.stats()
    lines = [
        f"Photographs: {stats['decodes']} whole decodes, "
        f"{stats['mipmaps_made']} mipmaps made, cache budget "
        f"{stats['budget_bytes'] / 2**30:.1f} GiB"
    ]
    in_core = sum(_in_core(cache, path) for path in dict.fromkeys(map(Path, paths)))
    if stats["decodes"] > in_core:
        lines.append(
            f"The cache decoded {in_core} photographs whole "
            f"{stats['decodes']} times, since their tiles are more than its "
            "budget."
        )
    return lines
