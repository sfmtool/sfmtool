# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the annotation item bindings: putting a stored edge on the bench,
starting one, the steps on its vertices, the offered tangent, and the commit
that writes it into the reconstruction."""

import numpy as np
import pytest

from sfmtool import bench as bench_module
from sfmtool.bench import (
    Bench,
    add_edge_vertex,
    commit_annotation,
    default_edge_label,
    offer_edge_vertex_tangent,
    put_annotation,
    remove_edge_vertex,
    reverse_edge,
    set_annotation_label,
    set_edge_sides,
    set_edge_vertex,
    set_edge_vertex_sides,
    set_edge_vertex_tangent,
    start_edge,
)
from sfmtool.fileio import verify_sfmr
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH

LEFT, RIGHT, BOTH = (True, False), (False, True), (True, True)


@pytest.fixture(scope="module")
def annotated():
    """The seoul_bull ground truth (17 images of 270 x 480), read and never
    written, with two edges: `ridge` through images 0, 0 and 3, and `frame`
    with both vertices in image 7."""
    recon = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    edge = {
        "vertex_counts": np.array([3, 2], dtype=np.uint32),
        "image_indexes": np.array([0, 0, 3, 7, 7], dtype=np.uint32),
        "vertices_xy": np.array(
            [[10.5, 20.25], [100.0, 20.25], [40.0, 50.0], [50.0, 60.0], [50.0, 90.0]],
            dtype=np.float32,
        ),
        "vertex_tangents_xy": np.array(
            [[1.0, 0.0], [0.6, 0.8], [0.0, -1.0], [0.0, 1.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
        "vertex_sides_left_right": np.array(
            [[1, 0], [1, 0], [1, 1], [0, 1], [0, 1]], dtype=np.uint8
        ),
        "labels": ["ridge", "frame"],
    }
    return recon.clone_with_changes(annotations={"edge": edge})


@pytest.fixture
def edited(annotated):
    return EditedReconstruction(annotated)


@pytest.fixture
def ridge(edited):
    return put_annotation(Bench(), edited, "edge", 0)[1]


def test_a_put_copies_the_row_and_labels_the_item(edited):
    bench = Bench()
    nxt, item = put_annotation(bench, edited, "edge", 0, version=7)
    assert nxt.labels == ["edge #0"]
    assert nxt.kind("edge #0") == "annotation"
    assert nxt.track("edge #0") is None
    assert nxt.measurement("edge #0") is None
    assert isinstance(item, bench_module.EditableAnnotation)
    assert item.kind == "edge"
    assert item.label == "ridge"
    assert item.origin == {"version": 7, "kind": "edge", "index": 0}
    assert item.vertices == [
        (0, (10.5, 20.25), (1.0, 0.0), LEFT),
        (0, (100.0, 20.25), (pytest.approx(0.6), pytest.approx(0.8)), LEFT),
        (3, (40.0, 50.0), (0.0, -1.0), BOTH),
    ]
    assert nxt.annotation("edge #0").label == "ridge"
    assert repr(item) == 'EditableAnnotation(kind=edge, label="ridge", 3 vertices)'
    again, _ = put_annotation(nxt, edited, "edge", 0)
    assert again.labels == ["edge #0", "edge #0 (2)"]


def test_a_row_or_kind_that_is_not_there_is_refused(edited):
    with pytest.raises(ValueError, match="there is no edge #2"):
        put_annotation(Bench(), edited, "edge", 2)
    with pytest.raises(ValueError, match="not a kind of annotation"):
        put_annotation(Bench(), edited, "corner", 0)


def test_replace_takes_an_annotation_and_with_origin_reseats_it(edited, ridge):
    bench, item = put_annotation(Bench(), edited, "edge", 0)
    seated = item.with_origin(9, 1)
    assert seated.origin == {"version": 9, "kind": "edge", "index": 1}
    nxt = bench.replace("edge #0", seated)
    assert nxt.annotation("edge #0").origin["index"] == 1
    with pytest.raises(ValueError, match="or an EditableAnnotation"):
        bench.replace("edge #0", 3)


def test_an_edge_started_from_a_vertex_holds_it_alone(annotated, edited):
    bench, item = start_edge(Bench(), edited, 3, (141.6, 198.4), (3.0, -4.0), RIGHT)
    stem = annotated.image_names[3].rsplit(".", 1)[0]
    assert bench.labels == [f"edge from {stem}@142,198"]
    assert bench.kind(bench.labels[0]) == "annotation"
    assert item.origin is None
    assert item.label == "edge 1"
    assert default_edge_label(bench, edited) == "edge 2"
    assert default_edge_label(Bench(), edited) == "edge 1"
    (vertex,) = item.vertices
    assert vertex[0] == 3
    assert vertex[1] == pytest.approx((141.6, 198.4))
    assert vertex[2] == pytest.approx((0.6, -0.8))
    assert vertex[3] == RIGHT
    with pytest.raises(ValueError, match="is outside image 3"):
        start_edge(Bench(), edited, 3, (-1.0, 5.0), (1.0, 0.0), LEFT)
    with pytest.raises(ValueError, match="past the reconstruction's 17 images"):
        start_edge(Bench(), edited, 17, (1.0, 5.0), (1.0, 0.0), LEFT)
    with pytest.raises(ValueError, match="is not a direction"):
        start_edge(Bench(), edited, 3, (1.0, 5.0), (0.0, 0.0), LEFT)
    with pytest.raises(ValueError, match="neither side flag set"):
        start_edge(Bench(), edited, 3, (1.0, 5.0), (1.0, 0.0), (False, False))


def test_adding_a_vertex_gives_a_new_item_or_refuses(edited, ridge):
    ended = add_edge_vertex(edited, ridge, 3, 6, (10.0, 20.0), (0.0, 2.0))
    # No flags given: those of the vertex before it, which is in image 3.
    assert ended.vertices[3] == (6, (10.0, 20.0), (0.0, 1.0), BOTH)
    assert ended.vertices[:3] == ridge.vertices
    between = add_edge_vertex(
        edited, ridge, 1, 0, (50.0, 20.0), (1.0, 0.0), sides=RIGHT
    )
    assert between.vertices[1] == (0, (50.0, 20.0), (1.0, 0.0), RIGHT)
    assert between.vertices[2:] == ridge.vertices[1:]
    with pytest.raises(ValueError, match="at an index from 1 to 3, so not at index 0"):
        add_edge_vertex(edited, ridge, 0, 0, (50.0, 20.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="so not at index 4"):
        add_edge_vertex(edited, ridge, 4, 0, (50.0, 20.0), (1.0, 0.0))
    with pytest.raises(ValueError, match=r"vertex 3's pixel \(270, 20\) is outside"):
        add_edge_vertex(edited, ridge, 3, 0, (270.0, 20.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="vertex 3 has neither side flag set"):
        add_edge_vertex(edited, ridge, 3, 0, (5.0, 20.0), (1.0, 0.0), (False, False))


def test_moving_a_vertex_keeps_its_flags_and_needs_a_tangent_in_another_image(
    edited, ridge
):
    moved = set_edge_vertex(edited, ridge, 1, 0, (110.5, 30.0))
    assert moved.vertices[1] == (0, (110.5, 30.0), ridge.vertices[1][2], LEFT)
    switched = set_edge_vertex(edited, ridge, 1, 4, (20.0, 30.0), tangent=(0.0, -3.0))
    assert switched.vertices[1] == (4, (20.0, 30.0), (0.0, -1.0), LEFT)
    assert switched.vertices[0] == ridge.vertices[0]
    with pytest.raises(ValueError, match="give its tangent in image 4"):
        set_edge_vertex(edited, ridge, 1, 4, (20.0, 30.0))
    with pytest.raises(ValueError, match="there is no vertex 3"):
        set_edge_vertex(edited, ridge, 3, 0, (20.0, 30.0))
    with pytest.raises(ValueError, match="past the reconstruction's 17 images"):
        set_edge_vertex(edited, ridge, 1, 99, (20.0, 30.0), (1.0, 0.0))


def test_the_tangent_and_the_sides_are_set_or_refused(ridge):
    turned = set_edge_vertex_tangent(ridge, 0, (0.0, 5.0))
    assert turned.vertices[0] == (0, (10.5, 20.25), (0.0, 1.0), LEFT)
    with pytest.raises(ValueError, match="is not a direction"):
        set_edge_vertex_tangent(ridge, 0, (float("nan"), 1.0))
    with pytest.raises(ValueError, match="there is no vertex 5"):
        set_edge_vertex_tangent(ridge, 5, (1.0, 0.0))

    sided = set_edge_vertex_sides(ridge, 0, RIGHT)
    assert [v[3] for v in sided.vertices] == [RIGHT, LEFT, BOTH]
    with pytest.raises(ValueError, match="vertex 0 has neither side flag set"):
        set_edge_vertex_sides(ridge, 0, (False, False))
    with pytest.raises(ValueError, match="there is no vertex 3"):
        set_edge_vertex_sides(ridge, 3, RIGHT)
    everywhere = set_edge_sides(ridge, RIGHT)
    assert [v[3] for v in everywhere.vertices] == [RIGHT, RIGHT, RIGHT]
    assert [v[:3] for v in everywhere.vertices] == [v[:3] for v in ridge.vertices]
    with pytest.raises(ValueError, match="neither side flag set"):
        set_edge_sides(ridge, (False, False))


def test_reversing_negates_the_tangents_and_exchanges_the_sides(ridge):
    reversed_ = reverse_edge(ridge)
    assert [v[:2] for v in reversed_.vertices] == [v[:2] for v in ridge.vertices[::-1]]
    assert reversed_.vertices[0][2] == (0.0, 1.0)
    assert reversed_.vertices[2][2] == (-1.0, 0.0)
    assert [v[3] for v in reversed_.vertices] == [BOTH, RIGHT, RIGHT]
    assert reverse_edge(reversed_).vertices == ridge.vertices


def test_removing_a_vertex_and_setting_the_label(ridge):
    shorter = remove_edge_vertex(ridge, 1)
    assert shorter.vertices == [ridge.vertices[0], ridge.vertices[2]]
    one = remove_edge_vertex(shorter, 0)
    with pytest.raises(ValueError, match="the edge's only vertex"):
        remove_edge_vertex(one, 0)
    with pytest.raises(ValueError, match="there is no vertex 1"):
        remove_edge_vertex(one, 1)
    renamed = set_annotation_label(ridge, "roof ridge")
    assert renamed.label == "roof ridge"
    assert renamed.vertices == ridge.vertices
    for label in ["façade 正面 🏠", "é" * 512]:
        assert set_annotation_label(ridge, label).label == label
    for label, message in [
        ("", "must not be empty or only white space"),
        ("  ", "must not be empty or only white space"),
        ("é" * 513, "at most 512 characters, and this one has 513"),
        ("a\0b", "control character, and this one holds U.0000 at index 1"),
        ("a\nb", "control character, and this one holds U.000A at index 1"),
        ("a\u2028b", "one line of text, and this one holds .* U.2028 at index 1"),
        ("a\ud800b", "surrogates not allowed"),
    ]:
        with pytest.raises(ValueError, match=message):
            set_annotation_label(ridge, label)


def test_a_tangent_is_offered_from_neighbours_in_the_same_image(edited, ridge):
    # Vertex 0's next vertex is in its image, to the right of it.
    assert offer_edge_vertex_tangent(ridge, 0) == {
        "tangent": (1.0, 0.0),
        "from": "next_vertex",
        "reason": None,
    }
    # Vertex 1's next vertex is in another image, so only the one before it
    # gives a direction.
    assert offer_edge_vertex_tangent(ridge, 1)["from"] == "previous_vertex"
    # Vertex 2 is alone in its image.
    alone = offer_edge_vertex_tangent(ridge, 2)
    assert alone["tangent"] is None and alone["from"] is None
    assert "no neighbouring vertex is in this vertex's image" in alone["reason"]
    # A vertex added between 0 and 1, below them, gets the bisector.
    bent = add_edge_vertex(edited, ridge, 1, 0, (55.25, 60.0), (1.0, 0.0))
    offer = offer_edge_vertex_tangent(bent, 1)
    assert offer["from"] == "bisector"
    assert offer["tangent"] == pytest.approx((1.0, 0.0), abs=1e-6)
    # Out and straight back: no bisector, and the reason says so.
    back = set_edge_vertex(edited, bent, 2, 0, (10.5, 20.25))
    offer = offer_edge_vertex_tangent(back, 1)
    assert offer["tangent"] is None
    assert "doubles back at this vertex, turning by 180 degrees" in offer["reason"]
    with pytest.raises(ValueError, match="there is no vertex 9"):
        offer_edge_vertex_tangent(ridge, 9)


def test_a_commit_of_the_row_as_it_stands_writes_nothing(edited):
    _, item = put_annotation(Bench(), edited, "edge", 1)
    _, report = commit_annotation(edited, item, 1, node="bull")
    assert report == {
        "index": 1,
        "replaced": True,
        "wrote": False,
        "label": "Committed edge #1 in bull: no effect, the row already holds it",
    }


def test_a_commit_replaces_or_appends_and_keeps_the_points(edited, ridge):
    renamed = set_annotation_label(ridge, "roof ridge")
    nxt, report = commit_annotation(edited, renamed, 0, node="bull")
    assert report == {
        "index": 0,
        "replaced": True,
        "wrote": True,
        "label": "Committed edge #0 in bull",
    }
    assert nxt.materialize()[0].annotations["edge"]["labels"] == ["roof ridge", "frame"]
    appended, report = commit_annotation(nxt, ridge, None, node="bull")
    assert report["label"] == "Added edge #2 in bull"
    assert appended.point_count == edited.point_count
    plain = appended.materialize()[0]
    assert plain.annotation_edge_count == 3
    assert plain.edge_vertex_count == 8
    assert plain.annotations["edge"]["labels"] == ["roof ridge", "frame", "ridge"]


def test_a_commit_refuses_what_a_stored_edge_may_not_be(edited, ridge):
    with pytest.raises(ValueError, match="there is no edge #5"):
        commit_annotation(edited, ridge, 5)
    one = remove_edge_vertex(remove_edge_vertex(ridge, 0), 0)
    with pytest.raises(ValueError, match="at least 2 vertices, and this one has 1"):
        commit_annotation(edited, one, 0)


def test_an_edge_made_step_by_step_is_saved_and_read_back(annotated, tmp_path):
    """Three vertices in two images, committed, saved, verified and read."""
    bare = EditedReconstruction(annotated.clone_with_changes(annotations=None))
    bench, edge = start_edge(Bench(), bare, 2, (30.0, 40.0), (1.0, 0.0), LEFT)
    edge = add_edge_vertex(bare, edge, 1, 2, (90.0, 40.0), (1.0, 1.0))
    edge = add_edge_vertex(bare, edge, 2, 5, (120.5, 300.25), (0.0, 1.0), BOTH)
    edge = set_annotation_label(edge, "table rim")
    committed, report = commit_annotation(bare, edge)
    assert report["label"] == "Added edge #0 in the reconstruction"
    out = tmp_path / "with_edge.sfmr"
    committed.materialize()[0].save(out, operation="test")
    valid, errors = verify_sfmr(out)
    assert valid, errors
    stored = SfmrReconstruction.load(out).annotations["edge"]
    assert stored["labels"] == ["table rim"]
    assert stored["vertex_counts"].tolist() == [3]
    assert stored["image_indexes"].tolist() == [2, 2, 5]
    assert stored["vertices_xy"].tolist() == [
        [30.0, 40.0],
        [90.0, 40.0],
        [120.5, 300.25],
    ]
    half = np.float32(np.sqrt(0.5))
    assert stored["vertex_tangents_xy"].tolist() == [
        [1.0, 0.0],
        [half, half],
        [0.0, 1.0],
    ]
    assert stored["vertex_sides_left_right"].tolist() == [[1, 0], [1, 0], [1, 1]]
    # Read back onto a bench, the row is the item that was committed.
    _, back = put_annotation(
        Bench(), EditedReconstruction(SfmrReconstruction.load(out)), "edge", 0
    )
    assert back.vertices == edge.vertices
    assert back.label == "table rim"
