# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the rotation-only start's Rust bindings
(``sfmtool.geometry.covisible_image_pairs``,
``rotation_edge_candidates_by_displacement``,
``rotation_edge_candidates_by_shared_clusters``,
``homography_rotation_edges``, ``ray_rotation_edges``, ``average_rotations``
and ``fit_rotation_only``; see ``specs/core/geometry/rotation-only-start.md``).

The synthetic capture is the far-field scene of the ``rotation_init`` binding
tests: cameras strung along +X panning across a near cloud and a distant
cloud, built in the optical pixel convention. The calls return canonical
rotations (the camera looks along -Z), so ground-truth rotations convert
through ``S = diag(1, -1, -1)`` (``R_canonical = S @ R_optical``).
"""

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import (
    CameraIntrinsics,
    average_rotations,
    covisible_image_pairs,
    fit_rotation_only,
    homography_rotation_edges,
    ray_rotation_edges,
    rotation_edge_candidates_by_displacement,
    rotation_edge_candidates_by_shared_clusters,
)

from .test_rotation_init_rust_bindings import (
    F0,
    H,
    S,
    W,
    _aligned_rotation_errors_deg,
    _far_field_scene,
)

EDGE_KEYS = {
    "image_pairs",
    "rotations",
    "offsets",
    "cluster_indexes",
    "positions_a",
    "positions_b",
    "far_field",
}


@pytest.fixture(scope="module")
def scene():
    return _far_field_scene(11)


PAIR_KEYS = {"image_pairs", "shared_clusters", "mean_displacements_px"}


@pytest.fixture(scope="module")
def covisible(scene):
    return covisible_image_pairs(scene["cluster"], scene["image"], scene["pos"])


@pytest.fixture(scope="module")
def candidates(covisible):
    return rotation_edge_candidates_by_displacement(
        **covisible, image_diagonal_px=float(np.hypot(W, H))
    )


@pytest.fixture(scope="module")
def edges(scene, candidates):
    return homography_rotation_edges(
        scene["cluster"],
        scene["image"],
        scene["pos"],
        candidates["image_pairs"],
        W,
        H,
        F0,
    )


def _camera():
    params = {
        "focal_length": F0,
        "principal_point_x": W / 2.0,
        "principal_point_y": H / 2.0,
    }
    return CameraIntrinsics("SIMPLE_PINHOLE", W, H, params)


def _angle_deg(a, b):
    c = (np.trace(a @ b.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def test_edges_layout_rotations_and_far_field(scene, edges):
    assert set(edges) == EDGE_KEYS
    pairs = edges["image_pairs"]
    n_edges = pairs.shape[0]
    assert n_edges >= 9
    assert pairs.dtype == np.uint32 and pairs.shape == (n_edges, 2)
    assert (pairs[:, 0] < pairs[:, 1]).all()
    assert edges["rotations"].shape == (n_edges, 3, 3)
    offsets = edges["offsets"]
    assert offsets.dtype == np.int64 and offsets.shape == (n_edges + 1,)
    n_corr = int(offsets[-1])
    assert edges["cluster_indexes"].shape == (n_corr,)
    assert edges["positions_a"].shape == (n_corr, 2)
    assert edges["positions_b"].shape == (n_corr, 2)
    assert edges["far_field"].dtype == np.bool_

    for e, (a, b) in enumerate(pairs):
        gt = S @ scene["rots"][b] @ scene["rots"][a].T @ S
        assert _angle_deg(edges["rotations"][e], gt) < 0.3
    far_cids = edges["cluster_indexes"][edges["far_field"]]
    assert (far_cids >= scene["far_start"]).mean() > 0.9


def test_three_calls_in_a_row_pose_the_capture(scene, edges):
    avg = average_rotations(edges["image_pairs"], edges["rotations"])
    assert set(avg) == {"image_indexes", "rotations", "root", "sweeps"}
    npt.assert_array_equal(avg["image_indexes"], np.arange(10, dtype=np.uint32))
    assert isinstance(avg["root"], int) and 1 <= avg["sweeps"] <= 20
    gt = [S @ r for r in scene["rots"]]
    assert _aligned_rotation_errors_deg(gt, list(avg["rotations"])).max() < 0.5

    fit = fit_rotation_only(
        [_camera()],
        np.zeros(10, np.uint32),
        avg["image_indexes"],
        avg["rotations"],
        scene["cluster"],
        scene["image"],
        scene["pos"],
        2.0,
    )
    n_cl = int(scene["cluster"].max()) + 1
    assert fit["bearings"].shape == (n_cl, 3)
    npt.assert_allclose(np.linalg.norm(fit["bearings"], axis=1), 1.0, atol=1e-12)
    refused = fit["refused"]
    npt.assert_array_equal(refused, ~(fit["residuals_px"] < 2.0))
    far = scene["cluster"] >= scene["far_start"]
    assert (~refused[far]).mean() > 0.95
    assert refused[~far].mean() > 0.8


def test_fit_leaves_unposed_images_out(scene):
    rots = [S @ r for r in scene["rots"]]
    fit = fit_rotation_only(
        [_camera()],
        np.zeros(10, np.uint32),
        np.arange(9, dtype=np.uint32),
        np.asarray(rots[:9]),
        scene["cluster"],
        scene["image"],
        scene["pos"],
        2.0,
    )
    unposed = scene["image"] == 9
    assert unposed.any()
    assert np.isnan(fit["residuals_px"][unposed]).all()
    assert not fit["refused"][unposed].any()
    assert np.isfinite(fit["residuals_px"][~unposed]).all()


def test_average_rotations_keeps_sparse_indexes():
    r = np.array(
        [[np.cos(0.1), 0, np.sin(0.1)], [0, 1, 0], [-np.sin(0.1), 0, np.cos(0.1)]]
    )
    pairs = np.array([[10, 2_000_000], [2_000_000, 7], [3, 4]], np.uint32)
    avg = average_rotations(pairs, np.stack([r, r, r]))
    npt.assert_array_equal(avg["image_indexes"], [7, 10, 2_000_000])
    assert avg["root"] == 2_000_000
    empty = average_rotations(np.zeros((0, 2), np.uint32), np.zeros((0, 3, 3)))
    assert empty["image_indexes"].shape == (0,) and empty["root"] is None


def test_covisible_pairs_and_the_displacement_rule(scene, covisible, candidates):
    assert set(covisible) == PAIR_KEYS
    pairs = covisible["image_pairs"]
    n = pairs.shape[0]
    assert pairs.dtype == np.uint32 and pairs.shape == (n, 2)
    assert (pairs[:, 0] < pairs[:, 1]).all()
    keys = pairs[:, 0].astype(np.int64) * 10 + pairs[:, 1]
    assert (np.diff(keys) > 0).all()
    assert covisible["shared_clusters"].dtype == np.uint32
    # The pair (0, 1)'s numbers, counted here from the observations.
    by_cluster = {}
    for c, i, p in zip(scene["cluster"], scene["image"], scene["pos"]):
        by_cluster.setdefault(int(c), {})[int(i)] = p
    shared = [m for m in by_cluster.values() if 0 in m and 1 in m]
    row = int(np.flatnonzero((pairs[:, 0] == 0) & (pairs[:, 1] == 1))[0])
    assert covisible["shared_clusters"][row] == len(shared)
    disp = np.mean([np.hypot(*(m[0] - m[1])) for m in shared])
    assert covisible["mean_displacements_px"][row] == pytest.approx(disp, rel=1e-12)

    assert set(candidates) == PAIR_KEYS | {
        "min_shared_clusters",
        "min_mean_displacement_px",
    }
    assert candidates["min_shared_clusters"] == 25
    assert candidates["min_mean_displacement_px"] == pytest.approx(
        0.05 * np.hypot(W, H)
    )
    picked = candidates["image_pairs"]
    assert 0 < len(picked) < n
    assert (candidates["shared_clusters"] >= 25).all()
    assert (
        candidates["mean_displacements_px"] >= candidates["min_mean_displacement_px"]
    ).all()
    # Image 0 proposes first: its three partners, by displacement descending.
    assert (picked[:3, 0] == 0).all()
    assert (np.diff(candidates["mean_displacements_px"][:3]) <= 0).all()


def test_the_shared_cluster_rule_reads_its_floor_off_the_data():
    pairs = np.array([[0, 1], [3, 2], [0, 2], [0, 3], [1, 2], [1, 3]], np.uint32)
    shared = np.array([10, 20, 20, 40, 20, 5], np.uint32)
    disp = np.ones(6)
    got = rotation_edge_candidates_by_shared_clusters(
        pairs, shared, disp, 3, min_pairs=2, pairs_per_image=1
    )
    assert got["min_shared_clusters"] == 20
    assert got["min_mean_displacement_px"] == 0.0
    npt.assert_array_equal(got["image_pairs"], [[0, 3], [0, 2], [1, 2]])
    npt.assert_array_equal(got["shared_clusters"], [40, 20, 20])
    default = rotation_edge_candidates_by_shared_clusters(pairs, shared, disp, 3)
    assert default["min_shared_clusters"] == 8
    npt.assert_array_equal(
        default["image_pairs"], [[0, 3], [0, 2], [1, 2], [3, 2], [0, 1]]
    )


def test_ray_edges_pose_the_capture_through_its_camera(scene, covisible):
    candidates = rotation_edge_candidates_by_shared_clusters(
        **covisible, image_count=10
    )
    found = ray_rotation_edges(
        [_camera()],
        np.zeros(10, np.uint32),
        scene["cluster"],
        scene["image"],
        scene["pos"],
        candidates["image_pairs"],
    )
    assert set(found) == EDGE_KEYS | {"inlier_counts"}
    pairs = found["image_pairs"]
    n_edges = pairs.shape[0]
    assert n_edges >= 9
    counts = found["inlier_counts"]
    assert counts.dtype == np.int64 and counts.shape == (n_edges,)
    offsets = found["offsets"]
    for e, (a, b) in enumerate(pairs):
        gt = S @ scene["rots"][b] @ scene["rots"][a].T @ S
        assert _angle_deg(found["rotations"][e], gt) < 0.3
        assert counts[e] == found["far_field"][offsets[e] : offsets[e + 1]].sum()
    far_cids = found["cluster_indexes"][found["far_field"]]
    assert (far_cids >= scene["far_start"]).mean() > 0.9

    avg = average_rotations(pairs, found["rotations"], weights=counts.astype(float))
    npt.assert_array_equal(avg["image_indexes"], np.arange(10, dtype=np.uint32))
    gt = [S @ r for r in scene["rots"]]
    assert _aligned_rotation_errors_deg(gt, list(avg["rotations"])).max() < 0.5


def test_edges_report_progress_and_can_be_cancelled(scene, candidates):
    from sfmtool.progress import Progress

    c, i, p = scene["cluster"], scene["image"], scene["pos"]
    pairs = candidates["image_pairs"]
    calls = {
        "pair table": lambda progress: covisible_image_pairs(
            c, i, p, progress=progress
        ),
        "homography": lambda progress: homography_rotation_edges(
            c, i, p, pairs, W, H, F0, progress=progress
        ),
        "rays": lambda progress: ray_rotation_edges(
            [_camera()], np.zeros(10, np.uint32), c, i, p, pairs, progress=progress
        ),
    }
    for name, call in calls.items():
        events = []
        call(Progress(on_event=events.append))
        assert events, name
        cancelled = Progress()
        cancelled.cancel()
        with pytest.raises(InterruptedError):
            call(cancelled)


def test_refused_input_raises_value_error(scene, candidates):
    c, i, p = scene["cluster"], scene["image"], scene["pos"]
    pairs = candidates["image_pairs"]
    with pytest.raises(ValueError, match="nondecreasing"):
        homography_rotation_edges(c[::-1].copy(), i, p, pairs, W, H, F0)
    with pytest.raises(ValueError, match="f0"):
        homography_rotation_edges(c, i, p, pairs, W, H, 0.0)
    with pytest.raises(ValueError, match="shape"):
        homography_rotation_edges(c, i, np.zeros((len(c), 3)), pairs, W, H, F0)
    with pytest.raises(ValueError, match="names image 10"):
        homography_rotation_edges(c, i, p, np.array([[0, 10]], np.uint32), W, H, F0)
    with pytest.raises(ValueError, match="repeats"):
        homography_rotation_edges(
            c, i, p, np.array([[0, 1], [1, 0]], np.uint32), W, H, F0
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        covisible_image_pairs(c[::-1].copy(), i, p)
    table = np.array([[0, 1], [2, 2]], np.uint32)
    for rule, arg in (
        (rotation_edge_candidates_by_displacement, 1000.0),
        (rotation_edge_candidates_by_shared_clusters, 3),
    ):
        with pytest.raises(ValueError, match="itself"):
            rule(table, np.ones(2, np.uint32), np.ones(2), arg)
        with pytest.raises(ValueError, match="entries"):
            rule(table[:1], np.ones(2, np.uint32), np.ones(1), arg)
        with pytest.raises(ValueError, match="displacement"):
            rule(table[:1], np.ones(1, np.uint32), np.array([np.nan]), arg)
    with pytest.raises(ValueError, match="image_diagonal_px"):
        rotation_edge_candidates_by_displacement(
            table[:1], np.ones(1, np.uint32), np.ones(1), np.inf
        )
    cam, zeros = [_camera()], np.zeros(10, np.uint32)
    with pytest.raises(ValueError, match="camera_indexes covers"):
        ray_rotation_edges(cam, zeros, c, i, p, np.array([[0, 10]], np.uint32))
    with pytest.raises(ValueError, match="samples"):
        ray_rotation_edges(cam, zeros, c, i, p, pairs, samples=0)
    with pytest.raises(ValueError, match="max_correspondences"):
        ray_rotation_edges(cam, zeros, c, i, p, pairs, max_correspondences=0)
    with pytest.raises(ValueError, match="max_error_px"):
        ray_rotation_edges(cam, zeros, c, i, p, pairs, max_error_px=np.nan)
    eye = np.eye(3)[None]
    with pytest.raises(ValueError, match="itself"):
        average_rotations(np.array([[1, 1]], np.uint32), eye)
    with pytest.raises(ValueError, match="not a rotation"):
        average_rotations(np.array([[0, 1]], np.uint32), 2.0 * eye)
    with pytest.raises(ValueError, match="entries"):
        average_rotations(np.array([[0, 1], [1, 2]], np.uint32), eye)
    one = np.array([0], np.uint32)
    with pytest.raises(ValueError, match="max_error_px"):
        fit_rotation_only([_camera()], one, one, eye, one, one, np.zeros((1, 2)), 0.0)
    with pytest.raises(ValueError, match="twice"):
        fit_rotation_only(
            [_camera()],
            np.zeros(2, np.uint32),
            np.array([1, 1], np.uint32),
            np.stack([np.eye(3), np.eye(3)]),
            one,
            one,
            np.zeros((1, 2)),
            2.0,
        )
    with pytest.raises(ValueError, match="cameras"):
        fit_rotation_only(
            [_camera()],
            np.array([1], np.uint32),
            one,
            eye,
            one,
            one,
            np.zeros((1, 2)),
            2.0,
        )


def _ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rx(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _weighted_graph():
    """Four images where the edge 0-2 is wrong by 20 degrees and light."""
    gt = [_ry(0.1 * i) for i in range(4)]
    pairs = np.array([[0, 1], [1, 2], [0, 2], [0, 3]], np.uint32)
    wrong = [0.0, 0.0, 20.0, 0.0]
    rots = np.stack(
        [_rx(np.radians(w)) @ gt[b] @ gt[a].T for (a, b), w in zip(pairs, wrong)]
    )
    return gt, pairs, rots, np.array([5.0, 5.0, 1.0, 5.0])


def test_weights_lessen_a_light_wrong_edge():
    gt, pairs, rots, weights = _weighted_graph()
    heavy = average_rotations(pairs, rots, weights=weights)
    plain = average_rotations(pairs, rots)
    err_heavy = _aligned_rotation_errors_deg(gt, list(heavy["rotations"]))[2]
    err_plain = _aligned_rotation_errors_deg(gt, list(plain["rotations"]))[2]
    assert err_heavy < 4.0
    assert err_heavy < 0.5 * err_plain
    ones = average_rotations(pairs, rots, weights=np.ones(4))
    npt.assert_array_equal(ones["rotations"], plain["rotations"])


def test_bad_weights_raise_value_error():
    _, pairs, rots, _ = _weighted_graph()
    with pytest.raises(ValueError, match="weights"):
        average_rotations(pairs, rots, weights=np.ones(3))
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            average_rotations(pairs, rots, weights=np.array([1.0, 1.0, bad, 1.0]))


def test_fit_reports_progress_and_can_be_cancelled(scene):
    from sfmtool.progress import Progress

    rots = np.stack([S @ r for r in scene["rots"]])
    args = (
        [_camera()],
        np.zeros(10, np.uint32),
        np.arange(10, dtype=np.uint32),
        rots,
        scene["cluster"],
        scene["image"],
        scene["pos"],
        2.0,
    )
    events = []
    fit_rotation_only(*args, progress=Progress(on_event=events.append))
    assert events
    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        fit_rotation_only(*args, progress=cancelled)


def test_average_reports_sweeps_and_can_be_cancelled():
    from sfmtool.progress import Progress

    _, pairs, rots, weights = _weighted_graph()
    events = []
    average_rotations(
        pairs, rots, weights=weights, progress=Progress(on_event=events.append)
    )
    assert events
    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        average_rotations(pairs, rots, progress=cancelled)
