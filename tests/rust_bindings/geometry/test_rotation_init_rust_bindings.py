# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the far-field rotation initialization Rust binding
(``sfmtool.geometry.rotation_init``; see
``specs/core/geometry/rotation-init.md``).

Synthetic scenes are built in the OpenCV/optical pixel convention (a point in
front has camera-frame ``z > 0``): cameras strung along +X panning across a
near cloud (strong parallax) plus a distant cloud whose parallax stays below
the homography gate. The kernel returns canonical world-to-camera poses (the
camera looks along −Z), so ground-truth rotations convert through
``S = diag(1, -1, -1)`` (``R_canonical = S @ R_optical``) for comparisons;
camera centers are convention-free.
"""

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import rotation_init
from tests.conftest import cancel_as_called

W, H = 1000, 1000
F0 = 800.0
S = np.diag([1.0, -1.0, -1.0])

EXPECTED_KEYS = {
    "outcome",
    "image_indexes",
    "quaternions_wxyz",
    "translations",
    "points",
    "point_at_infinity",
    "inlier_fractions",
}


# ── Helpers ────────────────────────────────────────────────────────────────


def _ry(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _project(r, c, x):
    """Optical-convention projection of world point x for camera (R, center)."""
    xc = r @ (x - c)
    if xc[2] <= 1e-6:
        return None
    u = F0 * xc[0] / xc[2] + W / 2.0
    v = F0 * xc[1] / xc[2] + H / 2.0
    if not (0 <= u < W and 0 <= v < H):
        return None
    return np.array([u, v])


def _far_field_scene(seed, n_img=10, n_near=130, n_far=160, noise=0.2):
    rng = np.random.default_rng(seed)
    mid = (n_img - 1) / 2.0
    rots = [_rx(rng.uniform(-0.01, 0.01)) @ _ry((i - mid) * 0.04) for i in range(n_img)]
    centers = [
        np.array([(i - mid) * 0.4, rng.uniform(-0.05, 0.05), 0.0]) for i in range(n_img)
    ]

    world = [rng.uniform([-4, -4, 4], [4, 4, 9]) for _ in range(n_near)]
    for _ in range(n_far):
        d = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), 1.0])
        world.append(d / np.linalg.norm(d) * rng.uniform(4000, 6000))

    cluster, image, pos = [], [], []
    far_start = None
    cid = 0
    for w_idx, x in enumerate(world):
        members = []
        for i in range(n_img):
            p = _project(rots[i], centers[i], x)
            if p is not None:
                members.append((i, p))
        if len(members) < 2:
            continue
        if w_idx >= n_near and far_start is None:
            far_start = cid
        for i, p in members:
            cluster.append(cid)
            image.append(i)
            pos.append(p + noise * rng.standard_normal(2))
        cid += 1
    return {
        "cluster": np.asarray(cluster, np.uint32),
        "image": np.asarray(image, np.uint32),
        "pos": np.asarray(pos, np.float64),
        "rots": rots,
        "centers": centers,
        "far_start": far_start,
    }


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _aligned_rotation_errors_deg(gt, est):
    acc = np.zeros((3, 3))
    for g, e in zip(gt, est):
        acc += g.T @ e
    u, _s, vt = np.linalg.svd(acc)
    gauge = u @ vt
    if np.linalg.det(gauge) < 0:
        gauge = -gauge
    errs = []
    for g, e in zip(gt, est):
        rel = e @ (g @ gauge).T
        errs.append(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
    return np.asarray(errs)


# ── Result layout and quality ──────────────────────────────────────────────


def test_dict_layout_and_rotations():
    sc = _far_field_scene(11)
    res = rotation_init(sc["cluster"], sc["image"], sc["pos"], W, H, F0, seed=0)
    assert res["outcome"] == "posed"
    assert set(res) == EXPECTED_KEYS
    n_posed = res["image_indexes"].shape[0]
    assert n_posed >= 8
    assert res["image_indexes"].dtype == np.uint32
    assert res["quaternions_wxyz"].shape == (n_posed, 4)
    assert res["translations"].shape == (n_posed, 3)
    n_cl = int(sc["cluster"].max()) + 1
    assert res["points"].shape == (n_cl, 3)
    assert res["point_at_infinity"].shape == (n_cl,)
    assert res["point_at_infinity"].dtype == np.bool_
    assert res["inlier_fractions"].shape == (n_posed,)

    # Sub-degree rotations after averaging: canonical GT is S @ R_optical.
    gt = [S @ sc["rots"][i] for i in res["image_indexes"]]
    est = [_quat_to_mat(q) for q in res["quaternions_wxyz"]]
    errs = _aligned_rotation_errors_deg(gt, est)
    assert errs.max() < 1.0, f"rotation errors {errs}"


def test_translations_match_up_to_similarity():
    sc = _far_field_scene(11)
    res = rotation_init(sc["cluster"], sc["image"], sc["pos"], W, H, F0, seed=0)
    assert res["outcome"] == "posed"
    est_c = np.array(
        [
            -(_quat_to_mat(q).T @ t)
            for q, t in zip(res["quaternions_wxyz"], res["translations"])
        ]
    )
    gt_c = np.array([sc["centers"][i] for i in res["image_indexes"]])
    xc = est_c - est_c.mean(0)
    yc = gt_c - gt_c.mean(0)
    cov = yc.T @ xc
    u, _s, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = -r
    scale = np.trace(r.T @ cov) / max(np.einsum("ij,ij", xc, xc), 1e-300)
    resid = np.linalg.norm(yc - scale * xc @ r.T, axis=1)
    spread = np.sqrt((yc**2).sum(1).mean())
    assert resid.max() < 0.05 * spread, f"residuals {resid} vs spread {spread}"

    # The rows the finishing adjustment stored as directions come back as unit
    # rows, and they are dominated by the far cloud.
    pts = res["points"]
    dirs = res["point_at_infinity"]
    assert dirs.sum() > 0
    npt.assert_allclose(np.linalg.norm(pts[dirs], axis=1), 1.0, atol=1e-9)
    assert (np.nonzero(dirs)[0] >= sc["far_start"]).mean() > 0.8


# ── Failure modes and budgets ──────────────────────────────────────────────


def test_min_images_poses_nothing_and_says_why():
    sc = _far_field_scene(11)
    res = rotation_init(
        sc["cluster"], sc["image"], sc["pos"], W, H, F0, seed=0, min_images=20
    )
    assert res == {
        "outcome": "component_too_small",
        "reason": "the largest connected component of the rotation edges has 10 "
        "images, fewer than 20",
    }


def test_all_parallax_scene_has_no_rotation_edge():
    rng = np.random.default_rng(5)
    n_img = 10
    mid = (n_img - 1) / 2.0
    rots = [_rx(rng.uniform(-0.02, 0.02)) @ _ry((i - mid) * 0.05) for i in range(n_img)]
    centers = [
        np.array([(i - mid) * 0.8, rng.uniform(-0.1, 0.1), 0.0]) for i in range(n_img)
    ]
    cluster, image, pos = [], [], []
    cid = 0
    for _ in range(250):
        x = rng.uniform([-4, -4, 3], [4, 4, 8])
        members = []
        for i in range(n_img):
            p = _project(rots[i], centers[i], x)
            if p is not None:
                members.append((i, p))
        if len(members) < 2:
            continue
        for i, p in members:
            cluster.append(cid)
            image.append(i)
            pos.append(p + 0.2 * rng.standard_normal(2))
        cid += 1
    res = rotation_init(
        np.asarray(cluster, np.uint32),
        np.asarray(image, np.uint32),
        np.asarray(pos, np.float64),
        W,
        H,
        F0,
        seed=0,
    )
    assert res == {
        "outcome": "no_rotation_edge",
        "reason": "no image pair validated as a rotation edge",
    }


# ── Determinism, layout guards, validation ─────────────────────────────────


def test_determinism_same_seed():
    sc = _far_field_scene(11)
    a = rotation_init(sc["cluster"], sc["image"], sc["pos"], W, H, F0, seed=42)
    b = rotation_init(sc["cluster"], sc["image"], sc["pos"], W, H, F0, seed=42)
    assert a["outcome"] == b["outcome"] == "posed"
    npt.assert_array_equal(a["image_indexes"], b["image_indexes"])
    npt.assert_array_equal(a["quaternions_wxyz"], b["quaternions_wxyz"])
    npt.assert_array_equal(a["translations"], b["translations"])
    npt.assert_array_equal(a["points"], b["points"])
    npt.assert_array_equal(a["inlier_fractions"], b["inlier_fractions"])


def test_fortran_order_positions_match_c_order():
    sc = _far_field_scene(11)
    pos_f = np.asfortranarray(sc["pos"])
    assert not pos_f.flags["C_CONTIGUOUS"]
    a = rotation_init(sc["cluster"], sc["image"], pos_f, W, H, F0, seed=0)
    b = rotation_init(
        sc["cluster"], sc["image"], np.ascontiguousarray(sc["pos"]), W, H, F0, seed=0
    )
    assert a["outcome"] == b["outcome"] == "posed"
    npt.assert_array_equal(a["image_indexes"], b["image_indexes"])
    npt.assert_array_equal(a["quaternions_wxyz"], b["quaternions_wxyz"])
    npt.assert_array_equal(a["translations"], b["translations"])
    npt.assert_array_equal(a["points"], b["points"])


def _call(cluster, image, pos, f0=F0, **kwargs):
    return rotation_init(
        np.asarray(cluster, np.uint32),
        np.asarray(image, np.uint32),
        np.asarray(pos, np.float64),
        W,
        H,
        f0,
        **kwargs,
    )


@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        (([0] * 10, [0] * 10, np.zeros((10, 3))), {}, "positions_xy must have shape"),
        (([], [], np.zeros((0, 2))), {}, "cluster_indexes is empty"),
        (
            ([0] * 10, [0] * 9, np.zeros((10, 2))),
            {},
            "image_indexes has 9 entries but cluster_indexes has 10",
        ),
        (
            ([0] * 10, [0] * 10, np.zeros((11, 2))),
            {},
            "positions_xy has 11 entries but cluster_indexes has 10",
        ),
        (([0, 0], [0, 1], np.zeros((2, 2))), {"f0": 0.0}, "f0 is 0"),
        (([0, 0], [0, 1], np.zeros((2, 2))), {"f0": float("nan")}, "f0 is NaN"),
        (
            ([0, 0], [0, 1], np.zeros((2, 2))),
            {"max_images": 1},
            "max_images is 1, and must be at least 2",
        ),
        (
            ([0, 1 << 27], [0, 1], np.zeros((2, 2))),
            {},
            "cluster index 134217728 is too large",
        ),
        (
            ([0, 2, 1], [0, 1, 2], np.zeros((3, 2))),
            {},
            r"cluster_indexes\[2\] is less than the entry before it",
        ),
        (
            ([0, 0], [0, 1], [[0.0, 0.0], [np.inf, 0.0]]),
            {},
            r"positions_xy\[1\] is not finite",
        ),
        (
            ([0, 0], [0, 1 << 27], np.zeros((2, 2))),
            {},
            "image index 134217728 is too large",
        ),
    ],
)
def test_refused_input_raises_value_error(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _call(*args, **kwargs)


# ── Progress and cancellation ──────────────────────────────────────────────


def test_reports_its_stages_and_stops_growth_at_max_images():
    from sfmtool.progress import Event, Progress

    sc = _far_field_scene(11)
    images = []

    def on_event(event):
        if isinstance(event, Event.Count) and event.unit == "image":
            images.append((event.done, event.total))

    progress = Progress(on_event=on_event)
    res = rotation_init(
        sc["cluster"],
        sc["image"],
        sc["pos"],
        W,
        H,
        F0,
        min_images=6,
        max_images=7,
        progress=progress,
    )
    assert res["outcome"] == "posed"
    top = [p.name for p in progress.collected().phases() if p.depth == 0]
    assert top == [
        "Rotation edges",
        "Rotation averaging",
        "Seed baseline",
        "Translation growth",
        "Finishing adjustment",
    ]
    assert images[0] == (2, 7)
    assert images[-1] == (len(res["image_indexes"]), 7) == (7, 7)


def test_a_cancelled_progress_raises_interrupted_error():
    from sfmtool.progress import Progress

    sc = _far_field_scene(11)
    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        rotation_init(
            sc["cluster"], sc["image"], sc["pos"], W, H, F0, progress=cancelled
        )


def test_a_cancel_while_the_call_runs_raises_interrupted_error():
    """A cancel that lands while the call runs stops it, which answers
    ``Cancelled``, raised as ``InterruptedError``, rather than handing back
    what it reached. A SIGINT pending as the call is entered runs a handler
    that cancels the ``Progress``. With no ``on_event`` the call runs on the
    calling thread and runs the handlers at its first event, its first stage
    opening, so the cancel lands inside that stage however fast the call is,
    and no later stage starts. A cancel as each later stage starts is checked
    in Rust, by ``a_cancel_during_a_stage_stops_the_call``."""
    from sfmtool.progress import Progress

    sc = _far_field_scene(11)
    progress = Progress()
    ended = cancel_as_called(
        "rotation_init",
        progress,
        lambda: rotation_init(
            sc["cluster"], sc["image"], sc["pos"], W, H, F0, progress=progress
        ),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
    assert [
        phase.name for phase in progress.collected().phases() if phase.depth == 0
    ] == ["Rotation edges"]
