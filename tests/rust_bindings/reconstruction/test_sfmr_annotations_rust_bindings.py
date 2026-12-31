# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Python bindings for `.sfmr` annotations, the edge kind: the dict
`read_sfmr` returns and `write_sfmr` and `SfmrReconstruction.from_data` take,
`clone_with_changes(annotations=...)`, the getter and the two counts, an image
subset, and `merge_edge_annotations`."""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.analysis import merge_edge_annotations
from sfmtool.fileio import read_sfmr, read_sfmr_metadata, verify_sfmr, write_sfmr
from sfmtool.geometry import CameraIntrinsics
from sfmtool.reconstruction import SfmrReconstruction

_COLUMNS = (
    "vertex_counts",
    "image_indexes",
    "vertices_xy",
    "vertex_tangents_xy",
    "vertex_sides_left_right",
)


def _sample_edges() -> dict:
    """The columns of two valid edges on the 17-image (270x480) seoul_bull
    dataset, the value of `annotations["edge"]`: one through images 0, 3 and
    5, and one with both vertices in image 7."""
    return {
        "vertex_counts": np.array([3, 2], dtype=np.uint32),
        "image_indexes": np.array([0, 3, 5, 7, 7], dtype=np.uint32),
        "vertices_xy": np.array(
            [[10.5, 20.25], [100.0, 200.5], [269.5, 479.5], [50.0, 60.0], [70.0, 80.0]],
            dtype=np.float32,
        ),
        "vertex_tangents_xy": np.array(
            [[1.0, 0.0], [0.6, 0.8], [0.0, -1.0], [-1.0, 0.0], [0.8, -0.6]],
            dtype=np.float32,
        ),
        "vertex_sides_left_right": np.array(
            [[1, 0], [0, 1], [1, 1], [1, 0], [1, 0]], dtype=np.uint8
        ),
        "labels": ["roof ridge", "door — frame"],
    }


def _assert_edges_equal(annotations: dict, rhs: dict) -> None:
    """`annotations`, a dict of kinds, holds the edge columns `rhs` and no
    other kind."""
    assert set(annotations.keys()) == {"edge"}
    lhs = annotations["edge"]
    assert set(lhs.keys()) == {*_COLUMNS, "labels"}
    for key in _COLUMNS:
        assert lhs[key].dtype == rhs[key].dtype, key
        assert lhs[key].shape == rhs[key].shape, key
        assert lhs[key].tobytes() == rhs[key].tobytes(), key
    assert lhs["labels"] == rhs["labels"]


def _changed(key, index, value) -> dict:
    edges = _sample_edges()
    edges[key] = edges[key].copy()
    edges[key][index] = value
    return edges


def test_read_sfmr_and_write_sfmr_carry_the_edges(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    data = read_sfmr(seoul_bull_ground_truth_sfmr)
    assert data["annotations"] is None
    assert "annotation_edge_count" not in data["metadata"]

    edges = _sample_edges()
    # Fortran-ordered and strided columns are taken as they are.
    given = dict(edges, vertices_xy=np.asfortranarray(edges["vertices_xy"]))
    out = tmp_path / "edges.sfmr"
    write_sfmr(out, dict(data, annotations={"edge": given}))
    assert verify_sfmr(out) == (True, [])
    assert read_sfmr_metadata(out)["annotation_edge_count"] == 2
    read = read_sfmr(out)
    _assert_edges_equal(read["annotations"], edges)

    # What was read writes the same section again, and `None` writes none.
    again = tmp_path / "again.sfmr"
    write_sfmr(again, read)
    assert (
        read_sfmr(again)["content_hash"]["annotations_xxh128"]
        == read["content_hash"]["annotations_xxh128"]
    )
    # The low-level writer takes the dict as it is: the count the metadata
    # still holds, with no edges, is refused, as a measurement count is.
    plain = tmp_path / "plain.sfmr"
    with pytest.raises(ValueError, match="annotation_edge_count is set"):
        write_sfmr(plain, dict(read, annotations=None))
    metadata = {
        k: v for k, v in read["metadata"].items() if k != "annotation_edge_count"
    }
    write_sfmr(plain, dict(read, annotations=None, metadata=metadata))
    assert read_sfmr(plain)["annotations"] is None
    assert "annotation_edge_count" not in read_sfmr_metadata(plain)
    assert "annotations_xxh128" not in read_sfmr(plain)["content_hash"]


def test_write_sfmr_refuses_what_the_format_refuses(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    data = read_sfmr(seoul_bull_ground_truth_sfmr)
    out = tmp_path / "refused.sfmr"
    cases = [
        (_changed("image_indexes", 1, 17), "out of range for 17 images"),
        (_changed("vertices_xy", (0, 0), 270.0), "outside image bounds"),
        (_changed("vertex_tangents_xy", (0, 0), 0.5), "a tangent is a unit vector"),
        (_changed("vertex_sides_left_right", (0, 0), 0), "neither side flag set"),
        (_changed("vertex_sides_left_right", (0, 1), 2), "each side flag is 0 or 1"),
        (_changed("vertex_counts", slice(None), [4, 1]), "at least 2 vertices"),
        (dict(_sample_edges(), labels=["a", " "]), "labels row 1 is .* be empty"),
        (dict(_sample_edges(), labels=["a", "b\0"]), "labels row 1 is .* U.0000"),
        (dict(_sample_edges(), labels=["a", "é" * 513]), "at most 512 characters"),
    ]
    for edges, message in cases:
        with pytest.raises(ValueError, match=message):
            write_sfmr(out, dict(data, annotations={"edge": edges}))
        assert not out.exists()


def test_the_dict_form_is_checked(seoul_bull_ground_truth_sfmr):
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    edges = _sample_edges()
    with pytest.raises(TypeError, match="dict of kinds or None"):
        recon.clone_with_changes(annotations=[edges])
    with pytest.raises(ValueError, match="unexpected kind 'corner'"):
        recon.clone_with_changes(annotations={"corner": edges})
    with pytest.raises(ValueError, match="names no kind"):
        recon.clone_with_changes(annotations={})
    with pytest.raises(TypeError, match=r"annotations\['edge'\] must be a dict"):
        recon.clone_with_changes(annotations={"edge": None})
    with pytest.raises(ValueError, match="unexpected key 'vertex_images'"):
        recon.clone_with_changes(annotations={"edge": dict(edges, vertex_images=1)})
    missing = {k: v for k, v in edges.items() if k != "vertex_tangents_xy"}
    with pytest.raises(KeyError, match="vertex_tangents_xy"):
        recon.clone_with_changes(annotations={"edge": missing})
    wrong_dtype = dict(edges, vertex_sides_left_right=np.ones((5, 2), dtype=bool))
    with pytest.raises(TypeError, match="vertex_sides_left_right.*2D uint8 array"):
        recon.clone_with_changes(annotations={"edge": wrong_dtype})
    with pytest.raises(TypeError, match=r"labels'\] must be a list of str"):
        recon.clone_with_changes(annotations={"edge": dict(edges, labels="ab")})
    with pytest.raises(TypeError, match=r"labels'\]\[1\] must be str"):
        recon.clone_with_changes(annotations={"edge": dict(edges, labels=["a", 2])})
    with pytest.raises(ValueError, match=r"labels'\]\[1\] holds a surrogate"):
        labels = ["a", "\ud800"]
        recon.clone_with_changes(annotations={"edge": dict(edges, labels=labels)})
    with pytest.raises(ValueError, match="labels row 1 is .* U.000A at index 1"):
        labels = ["a", "b\nc"]
        recon.clone_with_changes(annotations={"edge": dict(edges, labels=labels)})


def test_clone_with_changes_sets_checks_and_drops_the_edges(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    assert (recon.annotation_edge_count, recon.edge_vertex_count) == (0, 0)

    with_edges = recon.clone_with_changes(annotations={"edge": _sample_edges()})
    assert (with_edges.annotation_edge_count, with_edges.edge_vertex_count) == (2, 5)
    assert with_edges.metadata()["annotation_edge_count"] == 2
    # The source is not changed, and a clone that passes nothing keeps them.
    assert recon.annotation_edge_count == 0
    assert with_edges.clone_with_changes().edge_vertex_count == 5

    out = tmp_path / "saved.sfmr"
    with_edges.save(out, operation="xform")
    assert verify_sfmr(out) == (True, [])
    loaded = SfmrReconstruction.load(out)
    assert (loaded.annotation_edge_count, loaded.edge_vertex_count) == (2, 5)
    _assert_edges_equal(read_sfmr(out)["annotations"], _sample_edges())

    with pytest.raises(ValueError, match=r"clone_with_changes\(\): .*out of range"):
        recon.clone_with_changes(annotations={"edge": _changed("image_indexes", 0, 17)})

    # The kept edges are checked against the clone's cameras: one whose
    # images are smaller than a vertex's pixel refuses the clone.
    tiny = CameraIntrinsics(
        "SIMPLE_PINHOLE",
        100,
        100,
        {"focal_length": 80.0, "principal_point_x": 50.0, "principal_point_y": 50.0},
    )
    with pytest.raises(ValueError, match="outside image bounds"):
        with_edges.clone_with_changes(cameras=[tiny] * with_edges.camera_count)

    dropped = with_edges.clone_with_changes(annotations=None)
    assert (dropped.annotation_edge_count, dropped.edge_vertex_count) == (0, 0)
    assert "annotation_edge_count" not in dropped.metadata()


def test_from_data_takes_the_edges(seoul_bull_ground_truth_sfmr):
    workspace = Path(seoul_bull_ground_truth_sfmr).parent
    data = read_sfmr(seoul_bull_ground_truth_sfmr)
    recon = SfmrReconstruction.from_data(
        workspace, dict(data, annotations={"edge": _sample_edges()})
    )
    assert (recon.annotation_edge_count, recon.edge_vertex_count) == (2, 5)
    assert recon.metadata()["annotation_edge_count"] == 2
    with pytest.raises(ValueError, match="neither side flag set"):
        SfmrReconstruction.from_data(
            workspace,
            dict(
                data,
                annotations={"edge": _changed("vertex_sides_left_right", (4, 0), 0)},
            ),
        )


def test_an_image_subset_renumbers_and_drops_vertices(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    # No patch reaches the corner of image 3, so that vertex has no other image.
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr).clone_with_changes(
        annotations={"edge": _changed("vertices_xy", 1, (2.0, 2.0))}
    )
    # Images [7, 5, 0]: the first edge loses its vertex in image 3, and its
    # other two are in images 2 and 1 of the subset; the second is in image 0.
    subset = recon.subset_by_image_indices(
        np.array([7, 5, 0], dtype=np.uint32), drop_orphaned_points=True
    )
    assert (subset.annotation_edge_count, subset.edge_vertex_count) == (2, 4)
    out = tmp_path / "subset.sfmr"
    subset.save(out, operation="xform")
    assert verify_sfmr(out) == (True, [])
    edges = read_sfmr(out)["annotations"]["edge"]
    assert edges["vertex_counts"].tolist() == [2, 2]
    assert edges["image_indexes"].tolist() == [2, 1, 0, 0]
    assert edges["vertices_xy"].tolist() == [
        [10.5, 20.25],
        [269.5, 479.5],
        [50.0, 60.0],
        [70.0, 80.0],
    ]
    assert edges["vertex_sides_left_right"].tolist() == [[1, 0], [1, 1], [1, 0], [1, 0]]
    assert edges["labels"] == ["roof ridge", "door — frame"]

    # Without image 7 the second edge has no vertex left, and without image
    # 5 too the first has one: both are dropped.
    subset = recon.subset_by_image_indices(np.array([0, 1, 2], dtype=np.uint32))
    assert (subset.annotation_edge_count, subset.edge_vertex_count) == (0, 0)
    assert "annotation_edge_count" not in subset.metadata()


def test_the_edge_report_of_an_image_subset(seoul_bull_ground_truth_sfmr):
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    keep = np.array([7, 5, 0], dtype=np.uint32)
    counts = ("vertices_moved", "vertices_dropped", "edges_dropped")
    subset, report = recon.subset_by_image_indices_with_report(keep)
    assert report == {
        "distances": {"endpoints_moved": 0, "distances_dropped": 0, "text": None},
        "edges": dict.fromkeys(counts, 0) | {"text": None},
    }
    assert subset.image_count == 3

    # The vertex in image 3 is on a patch that one of the three images sees, and
    # one in its corner is on none.
    corner = _changed("vertices_xy", 1, (2.0, 2.0))
    for edges, expected, left in [
        (
            _sample_edges(),
            (1, 0, 0, "edges: 1 of 5 vertices moved to another image"),
            5,
        ),
        (corner, (0, 1, 0, "edges: 1 of 5 vertices dropped"), 4),
    ]:
        with_edges = recon.clone_with_changes(annotations={"edge": edges})
        subset, report = with_edges.subset_by_image_indices_with_report(keep)
        assert report["edges"] == dict(zip((*counts, "text"), expected))
        assert subset.edge_vertex_count == left
    with pytest.raises(ValueError):
        recon.subset_by_image_indices_with_report(np.array([99], dtype=np.uint32))


def test_the_distance_report_of_an_image_subset(seoul_bull_ground_truth_sfmr):
    """The first distance's endpoint in image 3 is on a patch that one of the
    three images sees, and the second's is in the corner, on none."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    x, y = _sample_edges()["vertices_xy"][1]
    distances = {
        "distances": np.array([2.5, 1.0], dtype=np.float32),
        "units": np.array([0, 0], dtype=np.uint8),
        "image_indexes": np.array([[3, 0], [0, 3]], dtype=np.uint32),
        "endpoints_xy": np.array(
            [[[x, y], [50, 60]], [[70, 80], [2, 2]]], dtype=np.float32
        ),
        "labels": ["ear to ear", "paw"],
    }
    subset, report = recon.clone_with_changes(
        annotations={"distance": distances}
    ).subset_by_image_indices_with_report(np.array([7, 5, 0], dtype=np.uint32))
    assert report["distances"] == {
        "endpoints_moved": 1,
        "distances_dropped": 1,
        "text": "distances: 1 endpoint moved to another image, 1 of 2 distances dropped",
    }
    assert report["edges"]["text"] is None
    assert subset.annotations["distance"]["labels"] == ["ear to ear"]


def test_the_annotations_getter_gives_the_dict_form(seoul_bull_ground_truth_sfmr):
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    assert recon.annotations is None
    with_edges = recon.clone_with_changes(annotations={"edge": _sample_edges()})
    _assert_edges_equal(with_edges.annotations, _sample_edges())
    # Each read builds a new dict, and what it gives is what the clone takes.
    assert with_edges.annotations is not with_edges.annotations
    again = recon.clone_with_changes(annotations=with_edges.annotations)
    _assert_edges_equal(again.annotations, _sample_edges())
    assert recon.annotations is None


def test_merge_edge_annotations_maps_drops_and_leaves_out_a_repeat(
    seoul_bull_ground_truth_sfmr,
):
    """Two inputs with the same images and edges. The mapping names the
    second input's images in another order and leaves its image 3 out."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    first = recon.clone_with_changes(annotations={"edge": _sample_edges()})
    second_edges = dict(_sample_edges(), labels=["ridge again", "frame again"])
    second = recon.clone_with_changes(annotations={"edge": second_edges})

    # Merged image i is the first input's image i; the second input's image 7
    # is that image too, and its images 0 and 5 are merged images 5 and 0.
    mapping = {f"image {i}": [(0, i)] for i in range(17)}
    mapping["image 7"].append((1, 7))
    mapping["image 5"].append((1, 0))
    mapping["image 0"].append((1, 5))
    merged = merge_edge_annotations([first, second], mapping)
    assert (merged["repeated"], merged["dropped_vertices"]) == (1, 1)
    assert merged["dropped_edges"] == 0
    edges = merged["edge"]
    # The first input's two edges; the second's first edge without its vertex
    # in image 3, its other two in the mapped images; its second edge, both
    # vertices in image 7, is the first input's and is left out.
    assert edges["labels"] == ["roof ridge", "door — frame", "ridge again"]
    assert edges["vertex_counts"].tolist() == [3, 2, 2]
    assert edges["image_indexes"].tolist() == [0, 3, 5, 7, 7, 5, 0]
    assert edges["vertices_xy"][5:].tolist() == [[10.5, 20.25], [269.5, 479.5]]
    assert edges["vertex_tangents_xy"][5:].tolist() == [[1.0, 0.0], [0.0, -1.0]]
    assert edges["vertex_sides_left_right"][5:].tolist() == [[1, 0], [1, 1]]
    # The merged dict is the form a clone takes.
    clone = first.clone_with_changes(annotations={"edge": merged["edge"]})
    assert (clone.annotation_edge_count, clone.edge_vertex_count) == (3, 7)

    # A mapping that names none of the second input's images drops its edges,
    # and one that names no input with edges gives no annotations.
    only_first = {f"image {i}": [(0, i)] for i in range(17)}
    merged = merge_edge_annotations([first, second], only_first)
    assert merged["edge"]["labels"] == ["roof ridge", "door — frame"]
    assert (merged["repeated"], merged["dropped_vertices"]) == (0, 5)
    assert merged["dropped_edges"] == 2
    merged = merge_edge_annotations([recon, recon], only_first)
    assert merged == {
        "edge": None,
        "repeated": 0,
        "dropped_vertices": 0,
        "dropped_edges": 0,
    }

    with pytest.raises(ValueError, match="names reconstruction 2"):
        merge_edge_annotations([first, second], {"image": [(2, 0)]})
    with pytest.raises(ValueError, match="names image 17 of reconstruction 0"):
        merge_edge_annotations([first, second], {"image": [(0, 17)]})


def test_both_kinds_share_one_annotations_value(tmp_path, seoul_bull_ground_truth_sfmr):
    """`annotations` holds a kind per key, in one section with one hash, and
    `clone_with_changes(annotations=...)` replaces every kind at once."""
    distance = {
        "distances": np.array([0.42], dtype=np.float32),
        "units": np.array([2], dtype=np.uint8),
        "image_indexes": np.array([[0, 3]], dtype=np.uint32),
        "endpoints_xy": np.array([[[10, 20], [30, 40]]], dtype=np.float32),
        "labels": ["ruler"],
    }
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    edges_only = recon.clone_with_changes(annotations={"edge": _sample_edges()})
    both = edges_only.clone_with_changes(
        annotations={**edges_only.annotations, "distance": distance}
    )
    assert (both.annotation_distance_count, both.annotation_edge_count) == (
        1,
        edges_only.annotation_edge_count,
    )
    out = tmp_path / "both.sfmr"
    write_sfmr(
        out, dict(read_sfmr(seoul_bull_ground_truth_sfmr), annotations=both.annotations)
    )
    assert verify_sfmr(out) == (True, [])
    read = read_sfmr(out)
    assert list(read["annotations"]) == ["distance", "edge"]
    _assert_edges_equal({"edge": read["annotations"]["edge"]}, _sample_edges())
    np.testing.assert_array_equal(
        read["annotations"]["distance"]["distances"], distance["distances"]
    )
    assert read["content_hash"]["annotations_xxh128"] is not None
    assert "measurements_xxh128" not in read["content_hash"]

    replaced = both.clone_with_changes(annotations={"distance": distance})
    assert set(replaced.annotations) == {"distance"}
    assert (replaced.annotation_distance_count, replaced.annotation_edge_count) == (
        1,
        0,
    )
