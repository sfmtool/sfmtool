# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Python bindings for `.sfmr` annotations, the edge kind: the dict
`read_sfmr` returns and `write_sfmr` and `SfmrReconstruction.from_data` take,
`clone_with_changes(annotations=...)`, the two counts, and an image subset."""

from pathlib import Path

import numpy as np
import pytest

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
        (dict(_sample_edges(), labels=["a", " "]), "must not be empty"),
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
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr).clone_with_changes(
        annotations={"edge": _sample_edges()}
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
