# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What a command says about the edges stored in a reconstruction
(``annotations/edge/`` of the ``.sfmr`` file): when its output holds fewer of
them than its input, and when it reports on a file."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._sfmtool.reconstruction import SfmrReconstruction


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def edge_subset_note(
    before: "SfmrReconstruction", report: dict[str, int]
) -> str | None:
    """The sentence for an image subset of ``before``, from the ``report`` of
    ``subset_by_image_indices_with_edge_report``: how many of the stored edges'
    vertices moved to a kept image, how many are gone, and how many edges went
    whole. ``None`` when nothing moved or was dropped, as for a reconstruction
    with no edges."""
    of_vertices = _count(before.edge_vertex_count, "edge vertex", "edge vertices")
    sentences = []
    if moved := report["vertices_moved"]:
        sentences.append(
            f"Moved {moved} of {of_vertices} from removed images to kept images "
            "that see the same place."
        )
    if report["vertices_dropped"] or report["edges_dropped"]:
        sentences.append(
            f"Dropped {report['vertices_dropped']} of {of_vertices} and "
            f"{report['edges_dropped']} of "
            f"{_count(before.annotation_edge_count, 'edge', 'edges')}: a vertex in "
            "a removed image is dropped where no kept image sees its place, and "
            "so is an edge left with fewer than two vertices."
        )
    return " ".join(sentences) or None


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
