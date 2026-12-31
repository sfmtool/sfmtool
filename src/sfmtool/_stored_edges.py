# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What a command says about the edges stored in a reconstruction
(``annotations/edge/`` of the ``.sfmr`` file): when its output leaves them out,
and when it reports on a file."""


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def edges_left_out_note(edge_count: int, command: str) -> str | None:
    """The sentence for a command whose output holds none of the
    ``edge_count`` edges stored in its input. ``None`` when there are none."""
    if edge_count == 0:
        return None
    return (
        f"Note: `{command}` does not carry edges over, so the output leaves "
        f"out the {_count(edge_count, 'edge', 'edges')} stored in the input."
    )


def edges_text(edge_count: int, vertex_count: int, image_count: int) -> str:
    """What `sfm inspect` says of a reconstruction's stored edges: how many
    there are, how many vertices they have together, and in how many images
    those vertices are."""
    return (
        f"{_count(edge_count, 'edge', 'edges')}, "
        f"{_count(vertex_count, 'vertex', 'vertices')} in "
        f"{_count(image_count, 'image', 'images')}"
    )
