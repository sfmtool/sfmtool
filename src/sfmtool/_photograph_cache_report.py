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


def photograph_cache_lines(cache) -> list[str]:
    """The `Photographs:` line of ``cache``'s whole decodes, mipmaps made and
    budget, and, when it decoded photographs whole more times than there are of
    them, a line saying so. No line for a cache that was asked for no
    photograph.

    A photograph decoded whole more than once had its tiles evicted while the
    command still read it: the photographs in core are more than the budget
    holds.
    """
    stats = cache.stats()
    if stats["hits"] + stats["misses"] == 0:
        return []
    lines = [
        f"Photographs: {stats['decodes']} whole decodes, "
        f"{stats['mipmaps_made']} mipmaps made, cache budget "
        f"{stats['budget_bytes'] / 2**30:.1f} GiB"
    ]
    if stats["decodes"] > stats["photographs_decoded"]:
        lines.append(
            f"The cache decoded {stats['photographs_decoded']} photographs whole "
            f"{stats['decodes']} times, since their tiles are more than its "
            "budget."
        )
    return lines
