# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What the commands that drop images, or build their output from parts, say
about the annotations a reconstruction stores, and what their output holds."""

import numpy as np

from sfmtool._stored_edges import edges_left_out_note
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


def test_the_note_counts_the_edges_left_out():
    assert edges_left_out_note(0, "sfm undistort") is None
    assert edges_left_out_note(1, "sfm undistort") == (
        "Note: `sfm undistort` does not carry edges over, so the output leaves "
        "out the 1 edge stored in the input."
    )
    assert "the 4 edges stored" in edges_left_out_note(4, "sfm densify")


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
        "observations)\n  Edges: 3 of 8 vertices dropped, 1 of 3 edges dropped\n"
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
    assert "Edges:" not in capsys.readouterr().out


def test_an_image_filter_moves_a_vertex_to_a_kept_image(
    seoul_bull_ground_truth_sfmr, capsys
):
    """A vertex just beside the keypoint of the longest track, in the first of
    its images, which the filter removes."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    points = recon.track_point_indexes
    rows = np.flatnonzero(points == np.bincount(points).argmax())
    image = int(recon.track_image_indexes[rows[0]])
    x, y = recon.keypoints_xy[rows[0]]
    last = int(recon.track_image_indexes[rows[-1]])
    edges = edges_in([[image, last, last]], ["seam"])
    # The line goes down the image, and right of a driver going down is the
    # smaller x: the keypoint, two pixels off.
    edges["edge"]["vertices_xy"][0] = (x + 2.0, y)
    edges["edge"]["vertex_tangents_xy"][:] = (0.0, 1.0)
    edges["edge"]["vertex_sides_left_right"][:] = (0, 1)
    recon = recon.clone_with_changes(annotations=edges)
    before = recon.resolve_edge_vertex(
        image, (x + 2.0, y), (0.0, 1.0), surface_left=False, surface_right=True
    )["chosen"]
    capsys.readouterr()

    kept = apply_transforms(recon, [ExcludeRangeFilter(RangeExpr(str(image + 1)))])
    out = capsys.readouterr().out
    assert "\n  Edges: 1 of 3 vertices moved to another image\n" in out
    assert (kept.annotation_edge_count, kept.edge_vertex_count) == (1, 3)
    after = kept.resolve_edge_annotations()[0]["vertices"][0]["chosen"]
    np.testing.assert_allclose(after["position"], before["position"], atol=1e-3)


def test_an_image_filter_moves_a_distances_endpoints(
    seoul_bull_ground_truth_sfmr, capsys
):
    """A distance between two keypoints of the longest track, in the first and the
    last of its images, both removed, and one from there to a corner no patch
    reaches."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    points = recon.track_point_indexes
    rows = np.flatnonzero(points == np.bincount(points).argmax())
    images = recon.track_image_indexes[rows]
    ends = [rows[images.argmin()], rows[images.argmax()]]
    first, last = (int(recon.track_image_indexes[row]) for row in ends)
    a, b = recon.keypoints_xy[ends]
    recon = recon.clone_with_changes(
        annotations={
            "distance": {
                "distances": np.array([0.25, 0.5], dtype=np.float32),
                "units": np.array([0, 0], dtype=np.uint8),
                "image_indexes": np.array([[first, last]] * 2, dtype=np.uint32),
                "endpoints_xy": np.array([[a, b], [a, (2, 2)]], dtype=np.float32),
                "labels": ["ear", "paw"],
            }
        }
    )
    capsys.readouterr()
    dropped = RangeExpr(f"{first + 1},{last + 1}")
    kept = apply_transforms(recon, [ExcludeRangeFilter(dropped)])
    assert (
        "\n  Distances: 2 endpoints moved to other images, 1 of 2 distances dropped\n"
    ) in capsys.readouterr().out
    assert kept.annotations["distance"]["labels"] == ["ear"]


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
