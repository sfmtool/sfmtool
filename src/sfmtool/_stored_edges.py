# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What a command says about the edges stored in a reconstruction
(``annotations/edge/`` of the ``.sfmr`` file) when its output holds fewer of
them than its input."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._sfmtool.reconstruction import SfmrReconstruction


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def dropped_edges_note(
    before: "SfmrReconstruction", after: "SfmrReconstruction"
) -> str | None:
    """The sentence for an image subset ``after`` of ``before``: how many of
    the stored edges' vertices were in a dropped image, and how many edges
    were dropped because fewer than two of their vertices were left. ``None``
    when nothing was dropped, as for a reconstruction with no edges."""
    vertices = before.edge_vertex_count
    edges = before.annotation_edge_count
    dropped_edges = edges - after.annotation_edge_count
    dropped_vertices = vertices - after.edge_vertex_count
    if dropped_edges == 0 and dropped_vertices == 0:
        return None
    return (
        f"Dropped {dropped_vertices} of "
        f"{_count(vertices, 'edge vertex', 'edge vertices')} and {dropped_edges} of "
        f"{_count(edges, 'edge', 'edges')}: a vertex in a removed image is dropped, "
        "and so is an edge left with fewer than two vertices"
    )


def edges_left_out_note(
    edge_count: int, command: str, source: str = "the input"
) -> str | None:
    """The sentence for a command whose output holds none of the
    ``edge_count`` edges stored in ``source``, its input or, for a command
    with several, its inputs together. ``None`` when there are none."""
    if edge_count == 0:
        return None
    return (
        f"Note: `{command}` does not carry edges over, so the output leaves "
        f"out the {_count(edge_count, 'edge', 'edges')} stored in {source}."
    )
