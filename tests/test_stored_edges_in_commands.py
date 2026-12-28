# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What the commands that drop images, or build their output from parts, say
about the edges a reconstruction stores, and what their output holds."""

import numpy as np

from sfmtool._stored_edges import dropped_edges_note, edges_left_out_note
from sfmtool._undistort_images import undistort_reconstruction_images
from sfmtool.fileio import read_sfmr, verify_sfmr
from sfmtool.reconstruction import RangeExpr, SfmrReconstruction
from sfmtool.xform import ExcludeRangeFilter, IncludeRangeFilter, apply_transforms


def edges_in(images, labels) -> dict:
    """The `annotations` dict of one edge per row of ``images``, each a list
    of the images its vertices are in, at pixels inside a 270x480 image."""
    flat = [image for row in images for image in row]
    v = len(flat)
    return {
        "edge": {
            "vertex_counts": np.array([len(row) for row in images], dtype=np.uint32),
            "image_indexes": np.array(flat, dtype=np.uint32),
            "vertices_xy": np.array(
                [[10.0 + 3 * j, 20.0 + 5 * j] for j in range(v)], dtype=np.float32
            ),
            "vertex_tangents_xy": np.array([[0.6, 0.8]] * v, dtype=np.float32),
            "vertex_sides_left_right": np.array([[1, 0]] * v, dtype=np.uint8),
            "labels": list(labels),
        }
    }


def test_the_notes_count_what_was_dropped_and_say_nothing_of_nothing():
    class Counts:
        def __init__(self, edges, vertices):
            self.annotation_edge_count = edges
            self.edge_vertex_count = vertices

    assert dropped_edges_note(Counts(3, 8), Counts(3, 8)) is None
    assert dropped_edges_note(Counts(0, 0), Counts(0, 0)) is None
    assert dropped_edges_note(Counts(3, 8), Counts(2, 5)) == (
        "Dropped 3 of 8 edge vertices and 1 of 3 edges: a vertex in a removed "
        "image is dropped, and so is an edge left with fewer than two vertices"
    )
    assert dropped_edges_note(Counts(1, 3), Counts(1, 2)).startswith(
        "Dropped 1 of 3 edge vertices and 0 of 1 edge:"
    )
    assert edges_left_out_note(0, "sfm merge") is None
    assert edges_left_out_note(1, "sfm merge") == (
        "Note: `sfm merge` does not carry edges over, so the output leaves out "
        "the 1 edge stored in the input."
    )
    assert "the 4 edges stored" in edges_left_out_note(4, "sfm densify")
    assert edges_left_out_note(3, "sfm merge", source="the inputs").endswith(
        "the 3 edges stored in the inputs."
    )


def test_an_image_filter_says_what_it_dropped_of_the_edges(
    seoul_bull_ground_truth_sfmr, tmp_path, capsys
):
    """File numbers 1-6 are images 0-5. The first edge keeps its three
    vertices there and loses the one in image 9; the second, in images 2 and
    12, is left one vertex and goes; the third is whole."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr).clone_with_changes(
        annotations=edges_in([[0, 9, 3, 5], [2, 12], [4, 4]], ["a", "b", "c"])
    )
    capsys.readouterr()
    kept = apply_transforms(recon, [IncludeRangeFilter(RangeExpr("1-6"))])
    out = capsys.readouterr().out
    assert (
        "  Dropped 3 of 8 edge vertices and 1 of 3 edges: a vertex in a removed "
        "image is dropped, and so is an edge left with fewer than two vertices\n"
    ) in out
    assert (kept.annotation_edge_count, kept.edge_vertex_count) == (2, 5)

    path = tmp_path / "kept.sfmr"
    kept.save(path, operation="xform")
    assert verify_sfmr(path) == (True, [])
    edges = read_sfmr(path)["annotations"]["edge"]
    assert edges["labels"] == ["a", "c"]
    assert edges["vertex_counts"].tolist() == [3, 2]
    assert edges["image_indexes"].tolist() == [0, 3, 5, 4, 4]

    # A filter that drops no vertex says nothing about the edges.
    apply_transforms(recon, [ExcludeRangeFilter(RangeExpr("17"))])
    assert "Dropped" not in capsys.readouterr().out


def test_undistort_leaves_the_edges_out_and_says_so(
    seoul_bull_workspace_once, tmp_path, capsys
):
    recon = SfmrReconstruction.load(seoul_bull_workspace_once)
    one = recon.subset_by_image_indices(np.array([0], dtype=np.uint32))
    with_edges = one.clone_with_changes(annotations=edges_in([[0, 0]], ["sill"]))
    assert with_edges.annotation_edge_count == 1

    _, _, sfmr_path = undistort_reconstruction_images(with_edges, tmp_path / "with")
    out = capsys.readouterr().out
    assert (
        "Note: `sfm undistort` does not carry edges over, so the output leaves "
        "out the 1 edge stored in the input.\n"
    ) in out
    assert read_sfmr(sfmr_path)["annotations"] is None
    assert verify_sfmr(sfmr_path) == (True, [])

    undistort_reconstruction_images(one, tmp_path / "without")
    assert "does not carry edges" not in capsys.readouterr().out
