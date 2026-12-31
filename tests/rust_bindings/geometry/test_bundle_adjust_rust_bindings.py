# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests of what a bundle adjustment binding takes and returns, through the
plain solve (``sfmtool.geometry.bundle_adjust_solve``) over every
observation: the cameras and their releases, points at infinity, held and
ranged points, protected observations and per-image corrections.

Canonical camera convention throughout: the camera looks along −Z, so an
in-front point has ``z < 0`` in camera frame. Rotations are built with numpy
(the test env has no scipy). The synthetic scene mirrors the Rust unit
tests: cameras on a shallow arc looking at the origin, points in a cloud
around it, observations by exact projection.
"""

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import CameraIntrinsics, bundle_adjust_solve


def _cam(f=500.0, w=640, h=480):
    return CameraIntrinsics.from_dict(
        {
            "model": "SIMPLE_PINHOLE",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": f,
                "principal_point_x": w / 2.0,
                "principal_point_y": h / 2.0,
            },
        }
    )


def _rotvec_to_matrix(v):
    """Rodrigues: rotation matrix from an axis-angle vector."""
    theta = np.linalg.norm(v)
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)


def _matrix_to_quat_wxyz(m):
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    if w > 1e-9:
        x = (m[2, 1] - m[1, 2]) / (4 * w)
        y = (m[0, 2] - m[2, 0]) / (4 * w)
        z = (m[1, 0] - m[0, 1]) / (4 * w)
    else:  # pragma: no cover - not hit by these scenes
        raise ValueError("quaternion near w=0 not needed here")
    return np.array([w, x, y, z])


def _look_at_origin(center):
    """World-to-camera rotation with the canonical −Z axis toward the origin."""
    z = center / np.linalg.norm(center)  # camera +Z points away from origin
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])  # rows = camera axes → world-to-camera


def _scene(n_img=6, n_pt=50, f=500.0, seed=7):
    rng = np.random.default_rng(seed)
    cam = _cam(f)
    rots, trans, centers = [], [], []
    for i in range(n_img):
        ang = 0.15 * (i - (n_img - 1) / 2)
        c = np.array([8.0 * np.sin(ang), 0.3 * rng.uniform(-1, 1), 8.0 * np.cos(ang)])
        r = _look_at_origin(c)
        rots.append(r)
        trans.append(-r @ c)
        centers.append(c)
    pts = rng.uniform(-2.0, 2.0, size=(n_pt, 3)) * np.array([1.0, 1.0, 0.75])
    uv, oi, op = [], [], []
    for p in range(n_pt):
        for i in range(n_img):
            c = rots[i] @ pts[p] + trans[i]
            if c[2] >= -0.5:
                continue
            u = f * (-c[0] / c[2]) + 320.0
            v = f * (c[1] / c[2]) + 240.0  # ray_to_pixel flips y internally
            uv.append([u, v])
            oi.append(i)
            op.append(p)
    # Recompute the observed pixels through the binding's own forward model so
    # the test does not depend on the projection's sign conventions.
    rays = np.array(
        [rots[i] @ pts[p] + trans[i] for i, p in zip(oi, op)], dtype=np.float64
    )
    uv = cam.ray_to_pixel_batch(np.ascontiguousarray(rays))
    quats = np.array([_matrix_to_quat_wxyz(r) for r in rots])
    return {
        "cam": cam,
        "quats": quats,
        "trans": np.array(trans),
        "points": pts,
        "uv": np.asarray(uv, dtype=np.float64),
        "obs_image": np.array(oi, dtype=np.uint32),
        "obs_point": np.array(op, dtype=np.uint32),
    }


def _focal(out, j=0):
    """The solved focal of camera ``j``, the model's first where it has two."""
    return out["cameras"][j].focal_lengths[0]


def _k1(out, j=0):
    """The solved radial coefficient of camera ``j``; 0.0 for a model without one."""
    return out["cameras"][j].parameters.get("radial_distortion_k1", 0.0)


def _bspline(out, j=0):
    """The solved spline coefficients of camera ``j``; empty for a model without one."""
    p = out["cameras"][j].parameters
    n = int(p.get("bspline_coeff_count", 0))
    return np.array([p[f"bspline_c{i}"] for i in range(n)], dtype=np.float64)


def _solve(cameras, image_camera, s, loss_scale, **kw):
    """One plain solve over every observation of ``s`` at a soft-L1 loss scale
    of ``loss_scale`` px: the noise level is 1 px, so a ``guard_sigmas`` is in
    pixels too."""
    return bundle_adjust_solve(
        list(cameras),
        image_camera,
        s["quats"],
        s["trans"],
        s["points"],
        s["uv"],
        s["obs_image"],
        s["obs_point"],
        np.ones(len(s["obs_point"]), dtype=bool),
        1.0,
        loss_scale,
        **kw,
    )


def _run(s, loss_scale=1.0, **kw):
    return _solve(
        [s["cam"]], np.zeros(len(s["quats"]), dtype=np.uint32), s, loss_scale, **kw
    )


def test_perfect_data_stays_put():
    s = _scene()
    out = _run(s)
    npt.assert_allclose(out["quaternions_wxyz"], s["quats"], atol=1e-6)
    npt.assert_allclose(out["translations"], s["trans"], atol=1e-5)
    assert _focal(out) == 500.0
    assert np.max(out["residual_norms"]) < 1e-5


def test_recovers_perturbed_poses_and_points():
    s = _scene()
    rng = np.random.default_rng(3)
    q_true = s["quats"].copy()
    # Perturb all but the first camera (gauge pin) and every point.
    pert = s["quats"].copy()
    for i in range(1, len(pert)):
        d = _rotvec_to_matrix(rng.uniform(-0.02, 0.02, 3))
        pert[i] = _matrix_to_quat_wxyz(d @ _quat_to_matrix(pert[i]))
    s["quats"] = pert
    s["trans"] = s["trans"] + np.concatenate(
        [np.zeros((1, 3)), rng.uniform(-0.05, 0.05, (len(pert) - 1, 3))]
    )
    s["points"] = s["points"] + rng.uniform(-0.05, 0.05, s["points"].shape)
    out = _run(s)
    res = out["residual_norms"]
    assert np.median(res) < 0.05, f"median {np.median(res)}"
    # Cameras land back near truth up to the free global gauge: compare the
    # relative rotations R_i · R_0ᵀ (gauge-invariant) against ground truth.
    r_est = [_quat_to_matrix(q) for q in out["quaternions_wxyz"]]
    r_true = [_quat_to_matrix(q) for q in q_true]
    for i in range(1, len(q_true)):
        rel = (r_est[i] @ r_est[0].T) @ (r_true[i] @ r_true[0].T).T
        ang = np.arccos(min(1.0, (np.trace(rel) - 1) / 2))
        assert ang < 5e-3, f"camera {i} relative rotation err {ang}"


def _quat_to_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_opt_f_recovers_focal():
    s = _scene(n_img=8, n_pt=60)
    s["cam"] = _cam(600.0)  # observations generated at f=500
    out = _run(s, opt_f=True)
    assert abs(_focal(out) - 500.0) < 5.0, _focal(out)


def _pp(out, j=0):
    """The solved principal point of camera ``j``."""
    p = out["cameras"][j].parameters
    return p["principal_point_x"], p["principal_point_y"]


def test_opt_pp_moves_the_principal_point_and_holds_the_focal():
    s = _scene(n_img=8, n_pt=60)
    start = s["cam"].to_dict()
    start["parameters"]["principal_point_x"] = 330.0
    s["cam"] = CameraIntrinsics.from_dict(start)  # observed through 320
    held = _run(dict(s, points=s["points"].copy()))
    assert _pp(held) == (330.0, 240.0)
    out = _run(s, opt_pp=True)
    cx, _ = _pp(out)
    assert abs(cx - 320.0) < abs(330.0 - 320.0) / 2, cx
    assert _focal(out) == 500.0


def test_degenerate_exit_passes_state_through():
    s = _scene(n_img=3, n_pt=6)
    out = _run(s, min_obs=len(s["uv"]) + 1)
    assert np.all(np.isinf(out["residual_norms"]))
    npt.assert_allclose(out["quaternions_wxyz"], s["quats"], atol=1e-12)
    npt.assert_allclose(out["translations"], s["trans"], atol=1e-12)


@pytest.mark.parametrize(
    ("model", "parameters"),
    [
        (
            "PINHOLE",
            {
                "focal_length_x": 500.0,
                "focal_length_y": 500.0,
                "principal_point_x": 320.0,
                "principal_point_y": 240.0,
            },
        ),
        (
            # The multi-coefficient fisheye family: `f` enters through a
            # `theta` recovered from `r/f`, so the kernel's `(u - cx)/f`
            # column is not its focal derivative even at k1 = k2 = 0.
            "RADIAL_FISHEYE",
            {
                "focal_length": 500.0,
                "principal_point_x": 320.0,
                "principal_point_y": 240.0,
                "radial_distortion_k1": 0.0,
                "radial_distortion_k2": 0.0,
            },
        ),
    ],
)
def test_opt_f_rejected_for_models_without_an_exact_focal_column(model, parameters):
    s = _scene()
    s["cam"] = CameraIntrinsics.from_dict(
        {"model": model, "width": 640, "height": 480, "parameters": parameters}
    )
    with pytest.raises(ValueError, match="opt_f requires"):
        _run(s, opt_f=True)


def _equidistant_cam(f, w=480, h=480):
    return CameraIntrinsics.from_dict(
        {
            "model": "SIMPLE_FISHEYE",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": f,
                "principal_point_x": w / 2.0,
                "principal_point_y": h / 2.0,
            },
        }
    )


def _wide_scene(f=130.0, n_img=8, n_pt=140, seed=5, cam=None):
    """A >180° capture: cameras inside a point shell, so a large share of
    every image's observations sit past 90° off-axis.

    ``cam`` overrides the equidistant camera the observations are generated
    through (the curvature-rung tests plant a `k1` in it).
    """
    rng = np.random.default_rng(seed)
    cam = _equidistant_cam(f) if cam is None else cam
    rots, trans = [], []
    for i in range(n_img):
        ang = 0.25 * (i - (n_img - 1) / 2)
        c = np.array([1.2 * np.sin(ang), 0.3 * rng.uniform(-1, 1), 1.2 * np.cos(ang)])
        r = _look_at_origin(c)
        rots.append(r)
        trans.append(-r @ c)
    theta = np.pi * (0.15 + 0.7 * rng.random(n_pt))
    phi = 2.0 * np.pi * rng.random(n_pt)
    rad = 6.0 + 1.5 * rng.uniform(-1, 1, n_pt)
    pts = np.stack(
        [
            rad * np.sin(theta) * np.cos(phi),
            rad * np.cos(theta),
            rad * np.sin(theta) * np.sin(phi),
        ],
        axis=1,
    )
    per_pt = [[] for _ in range(n_pt)]
    n_behind = 0
    for p in range(n_pt):
        for i in range(n_img):
            c = rots[i] @ pts[p] + trans[i]
            u, v = cam.ray_to_pixel(np.ascontiguousarray(c, dtype=np.float64))
            if np.hypot(u - 240.0, v - 240.0) > f * np.radians(105.0):
                continue  # outside a 210° image circle
            per_pt[p].append((i, [u, v], c[2] > 0.0))
    keep, uv, oi, op = [], [], [], []
    for p in range(n_pt):
        if len(per_pt[p]) < 2:
            continue
        cp = len(keep)
        keep.append(pts[p])
        for i, px, behind in per_pt[p]:
            n_behind += int(behind)
            uv.append(px)
            oi.append(i)
            op.append(cp)
    assert n_behind >= 50, f"scene is not wide enough: {n_behind}"
    return {
        "cam": cam,
        "quats": np.array([_matrix_to_quat_wxyz(r) for r in rots]),
        "trans": np.array(trans),
        "points": np.array(keep),
        "uv": np.asarray(uv, dtype=np.float64),
        "obs_image": np.array(oi, dtype=np.uint32),
        "obs_point": np.array(op, dtype=np.uint32),
    }


def test_opt_f_recovers_equidistant_focal_past_ninety_degrees():
    # Binding parity of the kernel's equidistant release: observations
    # generated at f = 130, the solve started 9% low (with the scene scaled to
    # match, since focal and depth trade), recovers the planted focal.
    s = _wide_scene(f=130.0)
    f_start = 118.3
    s["cam"] = _equidistant_cam(f_start)
    s["points"] = s["points"] * (f_start / 130.0)
    s["trans"] = s["trans"] * (f_start / 130.0)
    # The data carry no noise, so the solve runs close to least squares, at a
    # loss scale of 50 px: at 1 px the far observations' residuals, tens of
    # pixels at the start, weigh too little for 60 iterations to finish.
    out = _run(s, loss_scale=50.0, opt_f=True)
    assert abs(_focal(out) - 130.0) / 130.0 < 0.01, _focal(out)
    assert np.max(out["residual_norms"]) < 0.5


def test_equidistant_fixed_focal_is_bit_identical():
    s = _wide_scene(f=130.0)
    s["cam"] = _equidistant_cam(122.0)
    out = _run(s, opt_f=False)
    assert _focal(out) == 122.0


def test_fortran_order_inputs_match_c_order():
    # A Fortran-ordered 2-D array satisfies as_slice() with column-major
    # memory; the binding's to_contiguous! must not read it as row-major
    # (a silent transpose regression gave focal 309 instead of 500 here).
    s = _scene(n_img=8, n_pt=60)
    s["cam"] = _cam(600.0)
    ref = _run(s, opt_f=True)
    f = _scene(n_img=8, n_pt=60)
    f["cam"] = _cam(600.0)
    for key in ("quats", "trans", "points", "uv"):
        f[key] = np.asfortranarray(f[key])
    out = _run(f, opt_f=True)
    npt.assert_allclose(_focal(out), _focal(ref), rtol=0, atol=1e-9)
    npt.assert_allclose(out["translations"], ref["translations"], atol=1e-9)
    npt.assert_allclose(out["residual_norms"], ref["residual_norms"], atol=1e-9)


# ── Points at infinity ──────────────────────────────────────────────────


def _lowpar_scene(n_img=6, n_pt=80, f=500.0, noise=0.3, seed=11):
    """A low-parallax, near-planar scene with observation noise: cameras on a
    shallow look-at arc over a thin central cloud whose depth relief is ~1%
    of the viewing distance — the regime where a wrong focal trades against
    rotation bends under ``opt_f`` (the finite focal signal drowns in the
    pixel noise)."""
    rng = np.random.default_rng(seed)
    cam = _cam(f)
    rots, trans = [], []
    for i in range(n_img):
        ang = 0.04 * (i - (n_img - 1) / 2)
        c = np.array([8.0 * np.sin(ang), 0.1 * rng.uniform(-1, 1), 8.0 * np.cos(ang)])
        r = _look_at_origin(c)
        rots.append(r)
        trans.append(-r @ c)
    pts = rng.uniform(-1.0, 1.0, size=(n_pt, 3)) * np.array([1.2, 0.9, 0.06])
    uv, oi, op = [], [], []
    for p in range(n_pt):
        for i in range(n_img):
            c = rots[i] @ pts[p] + trans[i]
            if c[2] >= -0.5:
                continue
            u = f * (-c[0] / c[2]) + 320.0
            v = f * (c[1] / c[2]) + 240.0
            if not (0.0 <= u < 640.0 and 0.0 <= v < 480.0):
                continue
            uv.append([u, v])
            oi.append(i)
            op.append(p)
    rays = np.array(
        [rots[i] @ pts[p] + trans[i] for i, p in zip(oi, op)], dtype=np.float64
    )
    uv = np.asarray(cam.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    uv = uv + rng.uniform(-noise, noise, uv.shape)
    quats = np.array([_matrix_to_quat_wxyz(r) for r in rots])
    return {
        "cam": cam,
        "quats": quats,
        "trans": np.array(trans),
        "points": pts,
        "uv": np.ascontiguousarray(uv, dtype=np.float64),
        "obs_image": np.array(oi, dtype=np.uint32),
        "obs_point": np.array(op, dtype=np.uint32),
    }


def _add_direction_tracks(s, n_dir, rng, f=500.0, noise=0.0):
    """Append far-field direction tracks (world-frame unit directions, mostly
    along world −Z) observed by exact projection — plus optional pixel noise
    — in every camera where they land in-image and in front; returns the
    ``point_at_infinity`` mask."""
    rots = [_quat_to_matrix(q) for q in s["quats"]]
    n_pt = len(s["points"])
    dirs, rays, oi, op = [], [], [], []
    for j in range(n_dir):
        d = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25), -1.0])
        d /= np.linalg.norm(d)
        dirs.append(d)
        n_obs = 0
        for i, r in enumerate(rots):
            c = r @ d
            if c[2] >= 0.0:
                continue
            u = f * (-c[0] / c[2]) + 320.0
            v = f * (c[1] / c[2]) + 240.0
            if not (0.0 <= u < 640.0 and 0.0 <= v < 480.0):
                continue
            rays.append(c)
            oi.append(i)
            op.append(n_pt + j)
            n_obs += 1
        assert n_obs >= 2, f"direction {j} observed only {n_obs} times"
    uv = np.asarray(s["cam"].ray_to_pixel_batch(np.ascontiguousarray(np.array(rays))))
    uv = uv + rng.uniform(-noise, noise, uv.shape)
    s["points"] = np.vstack([s["points"], np.array(dirs)])
    s["uv"] = np.vstack([s["uv"], np.ascontiguousarray(uv, dtype=np.float64)])
    s["obs_image"] = np.concatenate([s["obs_image"], np.array(oi, dtype=np.uint32)])
    s["obs_point"] = np.concatenate([s["obs_point"], np.array(op, dtype=np.uint32)])
    mask = np.zeros(len(s["points"]), dtype=bool)
    mask[n_pt:] = True
    return mask


def test_point_at_infinity_absent_none_and_all_false_match_bitwise():
    # The finite-only kernel must be reproduced bit for bit by an absent
    # kwarg, an explicit None, and an all-False mask.
    runs = []
    for kw in (
        {},
        {"point_at_infinity": None},
        {"point_at_infinity": np.zeros(60, dtype=bool)},
    ):
        s = _scene(n_img=8, n_pt=60)
        s["cam"] = _cam(600.0)
        runs.append(_run(s, opt_f=True, **kw))
    ref = runs[0]
    for out in runs[1:]:
        assert _focal(out) == _focal(ref)
        npt.assert_array_equal(out["quaternions_wxyz"], ref["quaternions_wxyz"])
        npt.assert_array_equal(out["translations"], ref["translations"])
        npt.assert_array_equal(out["points"], ref["points"])
        npt.assert_array_equal(out["residual_norms"], ref["residual_norms"])


def test_direction_rows_returned_unit_at_fixpoint():
    s = _scene(n_img=6, n_pt=40)
    mask = _add_direction_tracks(s, 12, np.random.default_rng(5))
    d_true = s["points"][mask].copy()
    out = _run(s, point_at_infinity=mask)
    assert np.max(out["residual_norms"]) < 1e-5
    d = out["points"][mask]
    npt.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-9)
    npt.assert_allclose(d, d_true, atol=1e-6)


def test_directions_recover_focal_on_low_parallax_scene():
    # Binding parity of the kernel's rotation-lock test: finite-only opt_f
    # converges far from the true focal on the noisy low-parallax
    # near-planar scene; far-field direction tracks recover it.
    plain = _lowpar_scene()
    plain["cam"] = _cam(650.0)
    out_plain = _run(plain, opt_f=True, loss_scale=2.0, max_iters=150)
    assert abs(_focal(out_plain) - 500.0) > 25.0, _focal(out_plain)

    # Marked directions held as directions for the whole solve.
    s = _lowpar_scene()
    mask = _add_direction_tracks(s, 20, np.random.default_rng(17), noise=0.3)
    s["cam"] = _cam(650.0)
    out = _run(
        s,
        point_at_infinity=mask,
        free_points_cross=False,
        opt_f=True,
        loss_scale=2.0,
        max_iters=150,
    )
    assert abs(_focal(out) - 500.0) < 5.0, (_focal(out), _focal(out_plain))

    # By default the far tracks cross, solved in inverse depth: each can take a
    # small depth, so they hold the rotations less firmly and the focal lands
    # further off, still most of the way from the finite-only one.
    s = _lowpar_scene()
    mask = _add_direction_tracks(s, 20, np.random.default_rng(17), noise=0.3)
    s["cam"] = _cam(650.0)
    crossed = _run(
        s,
        point_at_infinity=mask,
        opt_f=True,
        loss_scale=2.0,
        max_iters=150,
    )
    assert abs(_focal(crossed) - 500.0) < 0.5 * abs(_focal(out_plain) - 500.0), (
        _focal(crossed),
        _focal(out_plain),
    )


def test_direction_only_image_keeps_its_camera_centre():
    s = _scene(n_img=6, n_pt=40)
    # An extra image on the arc that observes only directions.
    c = np.array([8.0 * np.sin(0.5), 0.2, 8.0 * np.cos(0.5)])
    r = _look_at_origin(c)
    s["quats"] = np.vstack([s["quats"], _matrix_to_quat_wxyz(r)])
    s["trans"] = np.vstack([s["trans"], -r @ c])
    extra = len(s["quats"]) - 1
    mask = _add_direction_tracks(s, 15, np.random.default_rng(9))
    assert np.any(s["obs_image"] == extra)
    # Perturb its pose: the rotation must refine back while the camera centre,
    # which directions do not read, stays where it started.
    s["quats"][extra] = _matrix_to_quat_wxyz(
        _rotvec_to_matrix(np.array([0.01, -0.008, 0.006])) @ r
    )
    s["trans"][extra] = s["trans"][extra] + np.array([0.3, -0.2, 0.1])
    centre = -_quat_to_matrix(s["quats"][extra]).T @ s["trans"][extra]
    r0_true = _quat_to_matrix(s["quats"][0])
    # The held centre is a property of marked directions held as
    # directions; under the default crossing they are solved in inverse depth.
    out = _run(s, point_at_infinity=mask, free_points_cross=False)
    rotation = _quat_to_matrix(out["quaternions_wxyz"][extra])
    # To the rounding of the pose, some 1e-15 of its 8 units at each step.
    npt.assert_allclose(-rotation.T @ out["translations"][extra], centre, atol=1e-11)
    # The global rotation gauge is free, so compare the relative rotation
    # against image 0.
    rel_est = (
        _quat_to_matrix(out["quaternions_wxyz"][extra])
        @ _quat_to_matrix(out["quaternions_wxyz"][0]).T
    )
    rel = rel_est @ (r @ r0_true.T).T
    ang = np.arccos(min(1.0, (np.trace(rel) - 1) / 2))
    assert ang < 1e-5, f"extra relative rotation err {ang}"


def test_fortran_order_with_mask_matches_c_order():
    def build():
        s = _scene(n_img=6, n_pt=40)
        mask = _add_direction_tracks(s, 10, np.random.default_rng(23))
        return s, mask

    s, mask = build()
    ref = _run(s, point_at_infinity=mask)
    f, fmask = build()
    for key in ("quats", "trans", "points", "uv"):
        f[key] = np.asfortranarray(f[key])
    out = _run(f, point_at_infinity=fmask)
    npt.assert_allclose(out["points"], ref["points"], atol=1e-9)
    npt.assert_allclose(out["translations"], ref["translations"], atol=1e-9)
    npt.assert_allclose(out["residual_norms"], ref["residual_norms"], atol=1e-9)


def test_point_at_infinity_shape_validation():
    s = _scene()
    with pytest.raises(ValueError, match="point_at_infinity"):
        _run(s, point_at_infinity=np.zeros(3, dtype=bool))


# ── Protected observations ──────────────────────────────────────────────


def test_protected_absent_none_and_all_false_match_bitwise():
    # The unprotected kernel must be reproduced bit for bit by an absent
    # kwarg, an explicit None, and an all-False mask.
    runs = []
    for kw_of_n_obs in (
        lambda n_obs: {},
        lambda n_obs: {"protected": None},
        lambda n_obs: {"protected": np.zeros(n_obs, dtype=bool)},
    ):
        s = _scene(n_img=8, n_pt=60)
        s["cam"] = _cam(600.0)
        runs.append(_run(s, opt_f=True, **kw_of_n_obs(len(s["uv"]))))
    ref = runs[0]
    for out in runs[1:]:
        assert _focal(out) == _focal(ref)
        npt.assert_array_equal(out["quaternions_wxyz"], ref["quaternions_wxyz"])
        npt.assert_array_equal(out["translations"], ref["translations"])
        npt.assert_array_equal(out["points"], ref["points"])
        npt.assert_array_equal(out["residual_norms"], ref["residual_norms"])


def _corrupt_track(s, victim, rng):
    """Mutually inconsistent beyond-guard offsets on one track. The signs
    alternate deterministically per observation so no common component exists
    for the track's free point to absorb (random signs can come out
    near-consistent and be fitted away); the magnitude stays moderate so the
    junk's soft-L1 cost — linear in the offset — cannot outweigh sacrificing
    the clean fit."""
    rows = np.nonzero(s["obs_point"] == victim)[0]
    s["uv"] = s["uv"].copy()
    for j, k in enumerate(rows):
        sx = 1.0 if j % 2 == 0 else -1.0
        sy = 1.0 if (j // 2) % 2 == 0 else -1.0
        s["uv"][k] += np.array([sx, sy]) * rng.uniform(40.0, 60.0, 2)
    return rows


def test_protected_track_passes_the_guard_unprotected_is_left_out():
    def build():
        s = _scene(n_img=6, n_pt=40)
        victim = int(s["obs_point"][0])
        _corrupt_track(s, victim, np.random.default_rng(29))
        return s, victim

    guard = 25.0
    # Unprotected: the guard leaves the corrupted track out of the solve, and
    # its point passes through bit-identical.
    s, victim = build()
    before = s["points"][victim].copy()
    out_plain = _run(s, guard_sigmas=guard)
    assert not np.isin(np.nonzero(s["obs_point"] == victim)[0], out_plain["kept"]).any()
    npt.assert_array_equal(out_plain["points"][victim], before)
    # Protected: the corrupted observations stay in the solve and the point
    # moves; the junk is pulled toward, never fitted.
    s, victim = build()
    protected = s["obs_point"] == victim
    out = _run(s, protected=protected, guard_sigmas=guard)
    assert np.any(out["points"][victim] != before)
    # The junk stays an outlier beyond the guard (pulled toward, not fitted)
    # and the clean majority still fits.
    assert np.max(out["residual_norms"][protected]) > 25.0
    assert np.median(out["residual_norms"][~protected]) < 1.0


def test_protected_composes_with_point_at_infinity():
    # Both masks apply with no special casing (smoke): a protected corrupted
    # direction observation stays in the solve and pulls its direction off
    # the truth that the clean observations pin.
    def build():
        s = _scene(n_img=6, n_pt=40)
        mask = _add_direction_tracks(s, 8, np.random.default_rng(31))
        victim = np.nonzero(mask)[0][2]
        k = int(np.nonzero(s["obs_point"] == victim)[0][0])
        s["uv"] = s["uv"].copy()
        s["uv"][k] += np.array([120.0, -90.0])
        return s, mask, victim, k

    # Both runs hold the marked directions as directions: under the default
    # crossing the storage decision re-fits a bearing over every observation
    # of its track, the guarded one included.
    guard = 25.0
    s, mask, victim, _k = build()
    d_true = s["points"][victim].copy()
    out_plain = _run(
        s, point_at_infinity=mask, free_points_cross=False, guard_sigmas=guard
    )
    npt.assert_allclose(out_plain["points"][victim], d_true, atol=1e-9)

    s, mask, victim, k = build()
    protected = np.zeros(len(s["uv"]), dtype=bool)
    protected[k] = True
    out = _run(
        s,
        point_at_infinity=mask,
        protected=protected,
        free_points_cross=False,
        guard_sigmas=guard,
    )
    d = out["points"][victim]
    npt.assert_allclose(np.linalg.norm(d), 1.0, atol=1e-9)
    ang = np.arccos(min(1.0, float(np.dot(d, d_true))))
    assert ang > 1e-6, "protected corrupted direction obs left no trace"


def test_protected_shape_validation():
    s = _scene()
    with pytest.raises(ValueError, match="protected"):
        _run(s, protected=np.zeros(3, dtype=bool))


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, np.inf, np.nan])
def test_protected_loss_scale_validation(bad_scale):
    s = _scene()
    with pytest.raises(ValueError, match="protected_loss_scale"):
        _run(s, protected_loss_scale=bad_scale)


def test_shape_validation():
    s = _scene()
    with pytest.raises(ValueError, match="uv"):
        _run(dict(s, uv=s["uv"][:, :1]))
    with pytest.raises(ValueError, match="out of range"):
        _run(dict(s, obs_point=np.full_like(s["obs_point"], 10_000)))


# ── The curvature rung: opt_k1 under SIMPLE_RADIAL_FISHEYE ────────────────


def _radial_fisheye_cam(f, k1, w=480, h=480):
    return CameraIntrinsics.from_dict(
        {
            "model": "SIMPLE_RADIAL_FISHEYE",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": f,
                "principal_point_x": w / 2.0,
                "principal_point_y": h / 2.0,
                "radial_distortion_k1": k1,
            },
        }
    )


def test_opt_k1_recovers_a_planted_curvature():
    # Binding parity of the kernel's recovery claim: observations generated
    # through a lens with k1 = 0.02, handed to the solver as an equidistant
    # one (k1 = 0). The rung puts the curvature back and the fit is
    # sub-pixel.
    f, k1_true = 130.0, 0.02
    s = _wide_scene(f=f, cam=_radial_fisheye_cam(f, k1_true))
    s["cam"] = _radial_fisheye_cam(f, 0.0)
    out = _run(s, opt_k1=True)
    assert _focal(out) == f, "the focal moved with opt_f off"
    assert abs(_k1(out) - k1_true) / k1_true < 0.1, _k1(out)
    assert np.max(out["residual_norms"]) < 0.5


def test_opt_f_and_opt_k1_release_together():
    f_true, k1_true = 130.0, 0.025
    s = _wide_scene(f=f_true, cam=_radial_fisheye_cam(f_true, k1_true))
    f_start = 124.0
    s["cam"] = _radial_fisheye_cam(f_start, 0.0)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    out = _run(s, opt_f=True, opt_k1=True)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    assert abs(_k1(out) - k1_true) / k1_true < 0.15, _k1(out)


def test_opt_k1_holds_at_zero_on_an_equidistant_scene():
    # The promotion SIMPLE_FISHEYE -> SIMPLE_RADIAL_FISHEYE(k1 = 0) is
    # only safe if releasing k1 on a genuinely equidistant capture leaves it
    # alone.
    f = 130.0
    s = _wide_scene(f=f, cam=_radial_fisheye_cam(f, 0.0))
    out = _run(s, opt_k1=True)
    assert abs(_k1(out)) < 1e-4, _k1(out)


def test_opt_f_accepts_the_radial_fisheye_model():
    f_true = 130.0
    s = _wide_scene(f=f_true, cam=_radial_fisheye_cam(f_true, 0.02))
    f_start = 118.3
    s["cam"] = _radial_fisheye_cam(f_start, 0.02)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    out = _run(s, opt_f=True)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    assert _k1(out) == 0.02, "an unreleased k1 moved"


@pytest.mark.parametrize("model", ["SIMPLE_PINHOLE", "SIMPLE_FISHEYE"])
def test_opt_k1_rejected_for_models_without_the_coefficient(model):
    s = _scene()
    if model == "SIMPLE_PINHOLE":
        cam = _cam()
    else:
        cam = _equidistant_cam(500.0, w=640, h=480)
    s["cam"] = cam
    with pytest.raises(
        ValueError, match="opt_k1 requires every camera to be SIMPLE_RADIAL_FISHEYE"
    ):
        _run(s, opt_k1=True)


def test_k1_returned_for_every_model():
    # The key is always present; it is 0.0 where the model has no such
    # parameter.
    s = _scene()
    assert _k1(_run(s)) == 0.0


# ── The spline rung: opt_bspline under SFMTOOL_FISHEYE ────────────────────


# A flattening 8-coefficient spline (monotone on [0, 2.0]): ~9 px of rim
# correction at f = 130.
_PLANTED_BSPLINE = [-0.001, -0.004, -0.01, -0.02, -0.03, -0.05, -0.07, -0.09]


def _sfmtool_fisheye_cam(f, bspline, theta_max=2.0, w=480, h=480):
    return CameraIntrinsics.from_dict(
        {
            "model": "SFMTOOL_FISHEYE",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": f,
                "principal_point_x": w / 2.0,
                "principal_point_y": h / 2.0,
                "bspline_theta_max": theta_max,
                "bspline_coeff_count": float(len(bspline)),
                **{f"bspline_c{i}": c for i, c in enumerate(bspline)},
            },
        }
    )


def test_opt_bspline_recovers_a_planted_spline():
    # Binding parity of the kernel's recovery claim: observations generated
    # through a flattening spline lens, handed to the solver with a zero
    # spline. The rung puts the spline back and the fit is sub-pixel.
    f = 130.0
    s = _wide_scene(f=f, cam=_sfmtool_fisheye_cam(f, _PLANTED_BSPLINE))
    s["cam"] = _sfmtool_fisheye_cam(f, [0.0] * 8)
    out = _run(s, opt_bspline=True)
    assert _focal(out) == f, "the focal moved with opt_f off"
    npt.assert_allclose(_bspline(out), _PLANTED_BSPLINE, atol=0.02)
    assert np.max(out["residual_norms"]) < 0.5


def test_opt_f_and_opt_bspline_release_together():
    f_true = 130.0
    s = _wide_scene(f=f_true, cam=_sfmtool_fisheye_cam(f_true, _PLANTED_BSPLINE))
    f_start = 124.0
    s["cam"] = _sfmtool_fisheye_cam(f_start, [0.0] * 8)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    out = _run(s, opt_f=True, opt_bspline=True)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    npt.assert_allclose(_bspline(out), _PLANTED_BSPLINE, atol=0.02)


def test_rounds_and_the_trend_regularization():
    # One record for the solve's one round, the trend on by default at 0.01,
    # None turning it off, and a support weight that is not positive and
    # finite refused by the kernel.
    f = 130.0
    s = _wide_scene(f=f, cam=_sfmtool_fisheye_cam(f, _PLANTED_BSPLINE))
    s["cam"] = _sfmtool_fisheye_cam(f, [0.0] * 8)
    default = _run(s, opt_bspline=True)
    assert len(default["rounds"]) == 1
    for r in default["rounds"]:
        assert set(r) == {"end", "kept_observations", "sigma_px", "start_cost", "cost"}
        assert r["end"] in {"converged", "settled_at_guard", "stopped"}
        assert 0 < r["kept_observations"] <= len(s["uv"])
        # Nothing is released per image, so no round weighs a prior.
        assert r["sigma_px"] is None
        assert np.isfinite(r["start_cost"]) and np.isfinite(r["cost"])
    on = _run(s, opt_bspline=True, bspline_trend=0.01)
    npt.assert_array_equal(_bspline(on), _bspline(default))
    off = _run(s, opt_bspline=True, bspline_trend=None)
    assert not np.array_equal(_bspline(on), _bspline(off))
    for bad in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="support weight"):
            _run(s, opt_bspline=True, bspline_trend=bad)


def test_opt_f_accepts_the_sfmtool_fisheye_model():
    f_true = 130.0
    s = _wide_scene(f=f_true, cam=_sfmtool_fisheye_cam(f_true, _PLANTED_BSPLINE))
    f_start = 118.3
    s["cam"] = _sfmtool_fisheye_cam(f_start, _PLANTED_BSPLINE)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    # The default budget of 60 iterations runs out before the focal arrives
    # from about one start in twenty of this kind.
    out = _run(s, opt_f=True, max_iters=200)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    npt.assert_array_equal(
        _bspline(out),
        _PLANTED_BSPLINE,
        err_msg="an unreleased spline moved",
    )


@pytest.mark.parametrize("model", ["SIMPLE_PINHOLE", "SIMPLE_RADIAL_FISHEYE"])
def test_opt_bspline_rejected_for_models_without_a_spline(model):
    s = _scene()
    if model == "SIMPLE_PINHOLE":
        s["cam"] = _cam()
    else:
        s["cam"] = _radial_fisheye_cam(500.0, 0.0, w=640, h=480)
    with pytest.raises(
        ValueError, match="opt_bspline requires every camera to be SFMTOOL_FISHEYE"
    ):
        _run(s, opt_bspline=True)


def test_opt_bspline_rejected_for_an_undefined_spline():
    # A coefficient vector too short to define the spline (the identity map)
    # carries nothing to release: rejected loudly rather than silently held
    # fixed.
    s = _scene()
    s["cam"] = _sfmtool_fisheye_cam(500.0, [], w=640, h=480)
    with pytest.raises(ValueError, match="defined spline"):
        _run(s, opt_bspline=True)


def test_opt_k1_and_opt_bspline_are_mutually_exclusive():
    # No model carries both parameters, so the combination is rejected with
    # the real reason — whatever the camera.
    s = _scene()
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run(s, opt_k1=True, opt_bspline=True)


def test_bspline_coefficients_returned_for_every_model():
    # The key is always present: empty where the model has no spline, and
    # the input coefficients (exactly) where it has one that is not
    # released.
    s = _scene()
    out = _run(s)
    assert _bspline(out).shape == (0,)
    f = 130.0
    s = _wide_scene(f=f, cam=_sfmtool_fisheye_cam(f, _PLANTED_BSPLINE))
    out = _run(s)
    npt.assert_array_equal(_bspline(out), _PLANTED_BSPLINE)
    # Both spline models, hence the name: the pinhole reports its own
    # coefficients through the same key. (Its scene helpers are defined
    # below, with the rest of the pinhole rung.)
    f = 250.0
    s = _wide_pinhole_scene(_sfmtool_pinhole_cam(f, _PLANTED_PINHOLE_BSPLINE), f=f)
    out = _run(s)
    npt.assert_array_equal(_bspline(out), _PLANTED_PINHOLE_BSPLINE)


# ── The spline rung: opt_bspline under SFMTOOL_PINHOLE ────────────────────


# A gently expanding 6-coefficient spline (monotone on [0, 0.85]): ~12 px of
# rim correction at f = 250.
_PLANTED_PINHOLE_BSPLINE = [0.002, 0.007, 0.014, 0.024, 0.036, 0.05]
_RHO_MAX = 0.85


def _sfmtool_pinhole_cam(f, bspline, rho_max=_RHO_MAX, w=480, h=480):
    return CameraIntrinsics.from_dict(
        {
            "model": "SFMTOOL_PINHOLE",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": f,
                "principal_point_x": w / 2.0,
                "principal_point_y": h / 2.0,
                "bspline_rho_max": rho_max,
                "bspline_coeff_count": float(len(bspline)),
                **{f"bspline_c{i}": c for i, c in enumerate(bspline)},
            },
        }
    )


def _wide_pinhole_scene(cam, f=250.0, n_img=10, n_pt=500, seed=5, rho_limit=0.82):
    """A perspective capture filling a circular field out to ``rho_limit``.

    Cameras sit on a shallow arc inside a shell of points; observations are
    kept only where the pixel radius stays inside ``f * rho_limit``, so every
    azimuth reaches the same rho and no spline coefficient's support is
    corner-only.
    """
    rng = np.random.default_rng(seed)
    rots, trans = [], []
    for i in range(n_img):
        ang = 0.25 * (i - (n_img - 1) / 2)
        c = np.array([1.2 * np.sin(ang), 0.3 * rng.uniform(-1, 1), 1.2 * np.cos(ang)])
        r = _look_at_origin(c)
        rots.append(r)
        trans.append(-r @ c)
    theta = np.pi * (0.15 + 0.7 * rng.random(n_pt))
    phi = 2.0 * np.pi * rng.random(n_pt)
    rad = 6.0 + 1.5 * rng.uniform(-1, 1, n_pt)
    pts = np.stack(
        [
            rad * np.sin(theta) * np.cos(phi),
            rad * np.cos(theta),
            rad * np.sin(theta) * np.sin(phi),
        ],
        axis=1,
    )
    per_pt = [[] for _ in range(n_pt)]
    n_wide = 0
    for p in range(n_pt):
        for i in range(n_img):
            c = rots[i] @ pts[p] + trans[i]
            px = cam.ray_to_pixel(np.ascontiguousarray(c, dtype=np.float64))
            if px is None:
                continue  # behind the camera: outside the pinhole domain
            u, v = px
            r = np.hypot(u - 240.0, v - 240.0)
            if r > f * rho_limit:
                continue
            per_pt[p].append((i, [u, v], r > f * 0.4))
    keep, uv, oi, op = [], [], [], []
    for p in range(n_pt):
        if len(per_pt[p]) < 2:
            continue
        cp = len(keep)
        keep.append(pts[p])
        for i, px, wide in per_pt[p]:
            n_wide += int(wide)
            uv.append(px)
            oi.append(i)
            op.append(cp)
    assert n_wide >= 100, f"scene is not wide enough: {n_wide}"
    return {
        "cam": cam,
        "quats": np.array([_matrix_to_quat_wxyz(r) for r in rots]),
        "trans": np.array(trans),
        "points": np.array(keep),
        "uv": np.asarray(uv, dtype=np.float64),
        "obs_image": np.array(oi, dtype=np.uint32),
        "obs_point": np.array(op, dtype=np.uint32),
    }


def test_opt_bspline_recovers_a_planted_pinhole_spline():
    # Binding parity of the kernel's recovery claim on the perspective spline
    # model: observations generated through an expanding lens, handed to the
    # solver with a zero spline.
    f = 250.0
    cam_true = _sfmtool_pinhole_cam(f, _PLANTED_PINHOLE_BSPLINE)
    s = _wide_pinhole_scene(cam_true, f=f)
    s["cam"] = _sfmtool_pinhole_cam(f, [0.0] * 6)
    # Close to least squares, at a loss scale of 50 px, as the data carry no
    # noise: at 1 px the trend regularization outweighs the outer
    # coefficients' few observations and holds them about half way.
    out = _run(s, loss_scale=50.0, opt_bspline=True)
    assert _focal(out) == f, "the focal moved with opt_f off"
    npt.assert_allclose(_bspline(out), _PLANTED_PINHOLE_BSPLINE, atol=0.01)
    assert np.max(out["residual_norms"]) < 0.5


def test_opt_f_and_opt_bspline_release_together_on_a_pinhole():
    f_true = 250.0
    s = _wide_pinhole_scene(
        _sfmtool_pinhole_cam(f_true, _PLANTED_PINHOLE_BSPLINE), f=f_true
    )
    f_start = 238.0
    s["cam"] = _sfmtool_pinhole_cam(f_start, [0.0] * 6)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    # The trend regularization is off: this is the kernel's exact recovery
    # from noise-free data, where the thinly reached outer coefficients' data
    # are exact and the trend moves the focal-depth-spline trade off them.
    out = _run(s, opt_f=True, opt_bspline=True, bspline_trend=None)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    npt.assert_allclose(_bspline(out), _PLANTED_PINHOLE_BSPLINE, atol=0.01)


def test_opt_f_accepts_the_sfmtool_pinhole_model():
    f_true = 250.0
    s = _wide_pinhole_scene(
        _sfmtool_pinhole_cam(f_true, _PLANTED_PINHOLE_BSPLINE), f=f_true
    )
    f_start = 232.0
    s["cam"] = _sfmtool_pinhole_cam(f_start, _PLANTED_PINHOLE_BSPLINE)
    s["points"] = s["points"] * (f_start / f_true)
    s["trans"] = s["trans"] * (f_start / f_true)
    out = _run(s, opt_f=True)
    assert abs(_focal(out) - f_true) / f_true < 0.01, _focal(out)
    npt.assert_array_equal(
        _bspline(out),
        _PLANTED_PINHOLE_BSPLINE,
        err_msg="an unreleased spline moved",
    )


def test_opt_bspline_rejected_for_an_undefined_pinhole_spline():
    # The same rule as the fisheye's: a coefficient vector too short to define
    # the spline carries nothing to release.
    s = _scene()
    s["cam"] = _sfmtool_pinhole_cam(500.0, [], w=640, h=480)
    with pytest.raises(ValueError, match="defined spline"):
        _run(s, opt_bspline=True)


def test_opt_bspline_rejection_names_both_spline_models():
    # The error a caller sees on a model without a spline lists both models
    # that have one.
    s = _scene()
    with pytest.raises(ValueError, match="SFMTOOL_FISHEYE or SFMTOOL_PINHOLE"):
        _run(s, opt_bspline=True)


def test_opt_f_rejection_names_the_spline_pinhole():
    s = _scene()
    s["cam"] = CameraIntrinsics.from_dict(
        {
            "model": "PINHOLE",
            "width": 640,
            "height": 480,
            "parameters": {
                "focal_length_x": 500.0,
                "focal_length_y": 502.0,
                "principal_point_x": 320.0,
                "principal_point_y": 240.0,
            },
        }
    )
    with pytest.raises(ValueError, match="SFMTOOL_PINHOLE; camera 0 is PINHOLE"):
        _run(s, opt_f=True)


# ── Free, ranged and held points ──────────────────────────────────────────


def _camera_center(quat_wxyz, t):
    """The camera centre `C = -Rᵀ t` of one world-to-camera pose."""
    return -_quat_to_matrix(quat_wxyz).T @ np.asarray(t, dtype=np.float64)


def _perturbed_scene(seed=11, n_img=6, n_pt=30):
    """A scene whose points and poses have been nudged off truth, so an
    unconstrained solve visibly moves both."""
    s = _scene(n_img=n_img, n_pt=n_pt)
    rng = np.random.default_rng(seed)
    s["points_true"] = s["points"].copy()
    s["points"] = s["points"] + rng.uniform(-0.08, 0.08, s["points"].shape)
    s["trans"] = s["trans"] + np.concatenate(
        [np.zeros((1, 3)), rng.uniform(-0.03, 0.03, (n_img - 1, 3))]
    )
    return s


def test_constraint_kwargs_at_their_off_position_change_nothing():
    # With the crossing off (it is on by default), the constraint arguments
    # left out, passed as None, and passed at their off values are the same
    # solve, bit for bit.
    runs = []
    for kw in (
        {"free_points_cross": False},
        {
            "held": None,
            "distance": None,
            "distance_from": None,
            "free_points_cross": False,
        },
        {
            "held": np.zeros(30, dtype=bool),
            "distance": np.full(30, np.nan),
            "distance_from": np.full(30, -1, dtype=np.int64),
            "free_points_cross": False,
        },
    ):
        s = _perturbed_scene()
        runs.append(_run(s, opt_f=True, **kw))
    ref = runs[0]
    for out in runs[1:]:
        assert _focal(out) == _focal(ref)
        npt.assert_array_equal(out["quaternions_wxyz"], ref["quaternions_wxyz"])
        npt.assert_array_equal(out["translations"], ref["translations"])
        npt.assert_array_equal(out["points"], ref["points"])
        npt.assert_array_equal(out["residual_norms"], ref["residual_norms"])
        npt.assert_array_equal(out["point_at_infinity"], ref["point_at_infinity"])
        assert out["free_point_decision"] is None


def test_point_at_infinity_is_reported_and_echoes_the_input_mask():
    # With the crossing off, the reported representation is the caller's own
    # mask: nothing re-decides it.
    s = _scene(n_img=6, n_pt=20)
    rng = np.random.default_rng(5)
    mask = _add_direction_tracks(s, 4, rng)
    out = _run(s, point_at_infinity=mask)
    npt.assert_array_equal(out["point_at_infinity"], mask)
    # A reported direction is a unit row of `points`; a reported position is not
    # normalized to anything.
    for p in np.flatnonzero(out["point_at_infinity"]):
        npt.assert_allclose(np.linalg.norm(out["points"][p]), 1.0, atol=1e-9)


def test_held_point_comes_back_bit_unchanged():
    s = _perturbed_scene()
    held = np.zeros(len(s["points"]), dtype=bool)
    held[3] = True
    before = s["points"][3].copy()

    free = _run(s)
    out = _run(s, held=held)

    npt.assert_array_equal(out["points"][3], before)
    # The same point moves when nothing holds it, so the test is not vacuous.
    assert np.linalg.norm(free["points"][3] - before) > 1e-6
    # A held point still forms residuals: its observations are scored.
    obs = np.flatnonzero(s["obs_point"] == 3)
    assert obs.size >= 2
    assert np.all(np.isfinite(out["residual_norms"][obs]))


def test_ranged_point_sits_at_its_distance_from_the_reference_image():
    s = _perturbed_scene()
    p, k = 4, 2
    centre = _camera_center(s["quats"][k], s["trans"][k])
    r = float(np.linalg.norm(s["points_true"][p] - centre))

    rng = np.full(len(s["points"]), np.nan)
    rng[p] = r
    origin = np.full(len(s["points"]), -1, dtype=np.int64)
    origin[p] = k

    out = _run(s, distance=rng, distance_from=origin)
    centre_out = _camera_center(out["quaternions_wxyz"][k], out["translations"][k])
    npt.assert_allclose(np.linalg.norm(out["points"][p] - centre_out), r, rtol=1e-9)
    assert not out["point_at_infinity"][p]


def test_ranged_point_accepts_a_mean_of_two_camera_centres():
    s = _perturbed_scene()
    p, ks = 4, [1, 2]
    origin_world = np.mean(
        [_camera_center(s["quats"][k], s["trans"][k]) for k in ks], axis=0
    )
    r = float(np.linalg.norm(s["points_true"][p] - origin_world))

    rng = np.full(len(s["points"]), np.nan)
    rng[p] = r
    origins = [-1] * len(s["points"])
    origins[p] = ks

    out = _run(s, distance=rng, distance_from=origins)
    centre_out = np.mean(
        [
            _camera_center(out["quaternions_wxyz"][k], out["translations"][k])
            for k in ks
        ],
        axis=0,
    )
    npt.assert_allclose(np.linalg.norm(out["points"][p] - centre_out), r, rtol=1e-9)


def test_infinite_distance_is_reported_as_a_direction():
    s = _scene(n_img=6, n_pt=20)
    rng_gen = np.random.default_rng(5)
    mask = _add_direction_tracks(s, 3, rng_gen)
    far = int(np.flatnonzero(mask)[0])

    distances = np.full(len(s["points"]), np.nan)
    distances[far] = np.inf
    # The caller's mask says nothing about this point; the distance decides.
    out = _run(s, distance=distances)

    assert out["point_at_infinity"][far]
    npt.assert_allclose(np.linalg.norm(out["points"][far]), 1.0, atol=1e-9)
    assert not out["point_at_infinity"][0]


def _in_cameras(out, p):
    """Point ``p`` in the first camera's frame, in units of the distance from
    the first camera to the last."""
    rots = [_quat_to_matrix(q) for q in out["quaternions_wxyz"]]
    centres = [-r.T @ t for r, t in zip(rots, out["translations"])]
    baseline = np.linalg.norm(centres[-1] - centres[0])
    return rots[0] @ (out["points"][p] - centres[0]) / baseline


def test_crossing_promotes_a_direction_whose_rays_carry_parallax():
    # A near point handed in marked as a direction: with the crossing off the
    # mark stands for the whole solve, and with it on the solve carries the
    # point in inverse depth and the storage decision reads the parallax its
    # own rays carry and stores it finite.
    s = _scene(n_img=8, n_pt=40)
    mask = np.zeros(len(s["points"]), dtype=bool)
    mask[7] = True
    given = {
        "quaternions_wxyz": s["quats"].copy(),
        "translations": s["trans"].copy(),
        "points": s["points"].copy(),
    }

    kept = _run(s, point_at_infinity=mask, free_points_cross=False)
    assert kept["point_at_infinity"][7]
    assert kept["free_point_decision"] is None

    # The crossing is the default.
    crossed = _run(s, point_at_infinity=mask)
    assert not crossed["point_at_infinity"][7]
    # The place and the scale of the world are free, so the point is compared in
    # the first camera's frame, in units of the baseline.
    npt.assert_allclose(_in_cameras(crossed, 7), _in_cameras(given, 7), atol=1e-6)
    # One storage decision at the end of the solve, at the noise level the
    # final round's residuals of finite points measure.
    decision = crossed["free_point_decision"]
    assert decision["decided"]
    assert decision["converged"]
    assert decision["to_finite"] == 1
    assert decision["to_direction"] == 0
    assert decision["unscored"] == 0
    assert decision["sigma_px"] is not None and decision["sigma_px"] > 0.0
    assert decision["observation_count"] > 0
    assert decision["outlier_count"] == 0


def test_held_and_ranged_on_one_point_is_rejected():
    s = _perturbed_scene()
    held = np.zeros(len(s["points"]), dtype=bool)
    held[2] = True
    distances = np.full(len(s["points"]), np.nan)
    distances[2] = np.inf
    with pytest.raises(ValueError, match="both held and ranged"):
        _run(s, held=held, distance=distances)


def test_finite_distance_without_an_origin_is_rejected():
    s = _perturbed_scene()
    distances = np.full(len(s["points"]), np.nan)
    distances[2] = 5.0
    with pytest.raises(ValueError, match="needs a distance_from"):
        _run(s, distance=distances)


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_non_positive_distance_is_rejected(bad):
    s = _perturbed_scene()
    distances = np.full(len(s["points"]), np.nan)
    distances[2] = bad
    with pytest.raises(ValueError, match="strictly positive"):
        _run(s, distance=distances)


def test_distance_from_past_the_image_set_is_rejected():
    s = _perturbed_scene()
    distances = np.full(len(s["points"]), np.nan)
    distances[2] = 5.0
    origin = np.full(len(s["points"]), -1, dtype=np.int64)
    origin[2] = 99
    with pytest.raises(ValueError, match="past the 6 images"):
        _run(s, distance=distances, distance_from=origin)


def test_constraint_shape_validation():
    s = _perturbed_scene()
    with pytest.raises(ValueError, match=r"held must have shape"):
        _run(s, held=np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match=r"distance must have shape"):
        _run(s, distance=np.full(3, np.nan))
    with pytest.raises(ValueError, match="one entry per point"):
        _run(s, distance_from=np.full(3, -1, dtype=np.int64))


# ── Several cameras ──────────────────────────────────────────────────────────


def _cam_pp(f, cx, cy):
    return CameraIntrinsics.from_dict(
        {
            "model": "SIMPLE_PINHOLE",
            "width": 640,
            "height": 480,
            "parameters": {
                "focal_length": f,
                "principal_point_x": cx,
                "principal_point_y": cy,
            },
        }
    )


_TWO_CAMERAS = (_cam_pp(500.0, 320.0, 240.0), _cam_pp(620.0, 327.0, 235.0))


def _two_camera_scene(n_img=10, n_pt=80):
    """``_scene``'s arc and cloud, odd images through the second camera."""
    s = _scene(n_img=n_img, n_pt=n_pt)
    image_camera = (np.arange(n_img) % 2).astype(np.uint32)
    rots = [_quat_to_matrix(q) for q in s["quats"]]
    uv, oi, op = [], [], []
    for p in range(n_pt):
        for i in range(n_img):
            c = rots[i] @ s["points"][p] + s["trans"][i]
            if c[2] >= -0.5:
                continue
            px = _TWO_CAMERAS[image_camera[i]].ray_to_pixel(c.tolist())
            if px is None or not (0 <= px[0] < 640 and 0 <= px[1] < 480):
                continue
            uv.append(px)
            oi.append(i)
            op.append(p)
    s["uv"] = np.asarray(uv, dtype=np.float64)
    s["obs_image"] = np.array(oi, dtype=np.uint32)
    s["obs_point"] = np.array(op, dtype=np.uint32)
    s["image_camera"] = image_camera
    return s


def _run_cameras(s, cameras, loss_scale=1.0, **kw):
    return _solve(cameras, s["image_camera"], s, loss_scale, **kw)


def test_two_cameras_each_come_back_as_they_went_in_without_a_release():
    s = _two_camera_scene()
    out = _run_cameras(s, _TWO_CAMERAS)
    assert len(out["cameras"]) == 2
    for solved, given in zip(out["cameras"], _TWO_CAMERAS):
        assert isinstance(solved, CameraIntrinsics)
        assert solved == given
    assert np.max(out["residual_norms"]) < 1e-5


def test_opt_f_recovers_each_camera_its_own_focal():
    s = _two_camera_scene()
    started = (_cam_pp(500.0 * 1.05, 320.0, 240.0), _cam_pp(620.0 * 0.96, 327.0, 235.0))
    out = _run_cameras(s, started, opt_f=True)
    assert abs(_focal(out, 0) - 500.0) / 500.0 < 0.01, _focal(out, 0)
    assert abs(_focal(out, 1) - 620.0) / 620.0 < 0.01, _focal(out, 1)


def test_camera_list_validation():
    s = _two_camera_scene()
    with pytest.raises(ValueError, match="at least one CameraIntrinsics"):
        _run_cameras(s, [])
    short = dict(s, image_camera=s["image_camera"][:-1])
    with pytest.raises(ValueError, match=r"image_camera must have shape \(n_img,\)"):
        _run_cameras(short, _TWO_CAMERAS)
    past = dict(s, image_camera=np.full_like(s["image_camera"], 2))
    with pytest.raises(ValueError, match="image_camera index 2 out of range"):
        _run_cameras(past, _TWO_CAMERAS)


def test_opt_f_names_the_camera_that_cannot_release_its_focal():
    s = _two_camera_scene()
    pinhole = CameraIntrinsics.from_dict(
        {
            "model": "PINHOLE",
            "width": 640,
            "height": 480,
            "parameters": {
                "focal_length_x": 620.0,
                "focal_length_y": 620.0,
                "principal_point_x": 327.0,
                "principal_point_y": 235.0,
            },
        }
    )
    with pytest.raises(ValueError, match="camera 1 is PINHOLE"):
        _run_cameras(s, [_TWO_CAMERAS[0], pinhole], opt_f=True)


# ── Per-image adjustments ──────────────────────────────────────────────────


def _adjusted_scene(offsets):
    """``_scene`` of 8 images whose image ``i`` is observed through the camera
    with ``offsets[i]`` (focal scale, a_x, a_y) applied."""
    s = _scene(n_img=8, n_pt=60)
    cam = s["cam"]
    rays = []
    for i, p in zip(s["obs_image"], s["obs_point"]):
        r = _quat_to_matrix(s["quats"][i])
        rays.append(r @ s["points"][p] + s["trans"][i])
    rays = np.asarray(rays)
    uv = np.empty((len(rays), 2))
    for i in range(len(s["quats"])):
        rows = s["obs_image"] == i
        f, ax, ay = offsets[i]
        uv[rows] = cam.with_adjustment(f, (ax, ay)).ray_to_pixel_batch(
            np.ascontiguousarray(rays[rows])
        )
    s["uv"] = uv
    return s


_OFFSETS = np.array(
    [[0.0, 0.004 * np.cos(1.3 * i), 0.004 * np.sin(0.7 * i + 1.0)] for i in range(8)]
)


def test_held_image_adjustments_are_read_by_every_observation():
    s = _adjusted_scene(_OFFSETS)
    out = _run(s, image_adjustments=_OFFSETS)
    assert np.max(out["residual_norms"]) < 1e-5
    npt.assert_array_equal(out["image_adjustments"], _OFFSETS)
    assert out["image_priors"] == [None]
    # Read through the shared camera alone, the same pixels do not fit.
    bare = _run(s)
    assert np.max(bare["residual_norms"]) > 0.05
    npt.assert_array_equal(bare["image_adjustments"], np.zeros((8, 3)))


def test_opt_image_pp_solves_each_image_about_the_mean():
    s = _adjusted_scene(_OFFSETS)
    out = _run(s, opt_image_pp=True)
    adj = out["image_adjustments"]
    assert adj.shape == (8, 3)
    # The images' offsets average zero, and the camera holds their mean.
    npt.assert_allclose(adj[:, 1:].mean(axis=0), 0.0, atol=1e-15)
    cx, cy = _pp(out)
    mean = _OFFSETS[:, 1:].mean(axis=0)
    assert abs(cx - (320.0 + 480.0 * mean[0])) < 0.5, cx
    assert abs(cy - (240.0 + 480.0 * mean[1])) < 0.5, cy
    assert np.median(out["residual_norms"]) < 0.05
    assert _focal(out) == 500.0
    np.testing.assert_array_equal(adj[:, 0], 0.0)
    (prior,) = out["image_priors"]
    assert prior["derived"]
    assert np.isnan(prior["widths"]["focal"])
    assert prior["widths"]["principal_point"] > 0.0


def test_a_fixed_image_prior_is_used_as_given():
    s = _adjusted_scene(_OFFSETS)
    out = _run(
        s,
        opt_image_f=True,
        opt_image_pp=True,
        image_prior={"fixed": {"focal": 0.02, "principal_point": 0.03}},
    )
    (prior,) = out["image_priors"]
    nan = pytest.approx(np.nan, nan_ok=True)
    assert prior == {
        "widths": {
            "focal": 0.02,
            "principal_point": 0.03,
            "radial_bspline": nan,
            "rolling_shutter": nan,
        },
        "derived": False,
        "spread": {
            "focal": nan,
            "principal_point": nan,
            "radial_bspline": nan,
            "rolling_shutter": nan,
        },
    }


def test_per_image_argument_validation():
    s = _adjusted_scene(_OFFSETS)
    with pytest.raises(
        ValueError, match=r"image_adjustments must have shape \(n_img, 3\)"
    ):
        _run(s, image_adjustments=_OFFSETS[:, :2])
    with pytest.raises(ValueError, match="image_prior has no key 'wide'"):
        _run(s, opt_image_pp=True, image_prior={"wide": {}})
    with pytest.raises(ValueError, match=r"image_prior\['floor'\] has no key 'f'"):
        _run(s, opt_image_pp=True, image_prior={"floor": {"f": 0.1}})
    with pytest.raises(ValueError, match="a prior width is a positive finite number"):
        _run(s, opt_image_pp=True, image_prior={"loose": {"focal": 0.0}})


def test_opt_image_f_names_the_camera_that_cannot_release_its_focal():
    s = _two_camera_scene()
    pinhole = CameraIntrinsics.from_dict(
        {
            "model": "PINHOLE",
            "width": 640,
            "height": 480,
            "parameters": {
                "focal_length_x": 620.0,
                "focal_length_y": 620.0,
                "principal_point_x": 327.0,
                "principal_point_y": 235.0,
            },
        }
    )
    with pytest.raises(ValueError, match="opt_image_f .* camera 1 is PINHOLE"):
        _run_cameras(s, [_TWO_CAMERAS[0], pinhole], opt_image_f=True)


# ── Per-image radial corrections and rolling-shutter rates ─────────────────


_RADIAL = np.array(
    [[3e-3 * np.cos(1.1 * i + 0.3), 3e-3 * np.sin(0.9 * i)] for i in range(10)]
)
_RADIAL -= _RADIAL.mean(axis=0)
_RATES = np.array(
    [
        [4e-3 * np.cos(0.8 * i), 4e-3 * np.sin(1.3 * i + 0.5), 3e-3 * np.cos(2.1 * i)]
        for i in range(10)
    ]
)
_RATES -= _RATES.mean(axis=0)


def _corrected_scene(radial, rates, scanlines="ROWS"):
    """``_wide_pinhole_scene`` whose image ``i`` is observed through the planted
    spline camera with ``radial[i]`` and ``rates[i]`` applied."""
    cam = _sfmtool_pinhole_cam(250.0, _PLANTED_PINHOLE_BSPLINE)
    s = _wide_pinhole_scene(cam)
    rays = []
    for i, p in zip(s["obs_image"], s["obs_point"]):
        r = _quat_to_matrix(s["quats"][i])
        rays.append(r @ s["points"][p] + s["trans"][i])
    rays = np.asarray(rays)
    uv = np.empty((len(rays), 2))
    for i in range(len(s["quats"])):
        rows = s["obs_image"] == i
        image = cam.with_adjustment(
            radial_bspline=tuple(radial[i]),
            rolling_shutter=tuple(rates[i]),
            rolling_shutter_scanlines=scanlines,
        )
        uv[rows] = image.ray_to_pixel_batch(np.ascontiguousarray(rays[rows]))
    s["uv"] = uv
    return s


def test_held_corrections_are_read_and_returned_as_given():
    s = _corrected_scene(_RADIAL, _RATES)
    out = _run(
        s,
        image_radial_bspline_adjustments=_RADIAL,
        image_rolling_shutter_rates=_RATES,
        rolling_shutter_scanlines=["ROWS"],
    )
    assert np.max(out["residual_norms"]) < 1e-5
    npt.assert_array_equal(out["image_radial_bspline_adjustments"], _RADIAL)
    npt.assert_array_equal(out["image_rolling_shutter_rates"], _RATES)
    npt.assert_array_equal(out["image_adjustments"], np.zeros((10, 3)))
    assert out["image_priors"] == [None]
    # Without them, the same pixels do not fit.
    bare = _run(s)
    assert np.max(bare["residual_norms"]) > 0.05
    npt.assert_array_equal(bare["image_rolling_shutter_rates"], np.zeros((10, 3)))


@pytest.mark.parametrize("scanlines", ["ROWS", "COLUMNS"])
def test_released_corrections_are_recovered_about_their_mean(scanlines):
    s = _corrected_scene(_RADIAL, _RATES, scanlines)
    out = _run(
        s,
        opt_image_radial_bspline=True,
        opt_image_rolling_shutter=True,
        rolling_shutter_scanlines=[scanlines],
    )
    radial = out["image_radial_bspline_adjustments"]
    rates = out["image_rolling_shutter_rates"]
    assert radial.shape == (10, 2) and rates.shape == (10, 3)
    npt.assert_allclose(radial, _RADIAL, atol=3e-4)
    npt.assert_allclose(rates, _RATES, atol=3e-4)
    # The mean rate is held where it started, and the mean radial correction
    # is moved into the camera's spline.
    npt.assert_allclose(rates.mean(axis=0), 0.0, atol=1e-8)
    npt.assert_allclose(radial.mean(axis=0), 0.0, atol=1e-15)
    assert np.median(out["residual_norms"]) < 0.05
    (prior,) = out["image_priors"]
    assert prior["derived"]
    assert set(prior["widths"]) == {
        "focal",
        "principal_point",
        "radial_bspline",
        "rolling_shutter",
    }
    assert np.isnan(prior["widths"]["focal"])
    assert prior["widths"]["radial_bspline"] > 0.0
    assert prior["widths"]["rolling_shutter"] > 0.0


def test_fixed_correction_widths_are_used_as_given():
    s = _corrected_scene(_RADIAL, _RATES)
    out = _run(
        s,
        opt_image_radial_bspline=True,
        opt_image_rolling_shutter=True,
        rolling_shutter_scanlines=["ROWS"],
        image_prior={"fixed": {"radial_bspline": 0.004, "rolling_shutter": 0.005}},
    )
    (prior,) = out["image_priors"]
    assert not prior["derived"]
    assert prior["widths"]["radial_bspline"] == 0.004
    assert prior["widths"]["rolling_shutter"] == 0.005


def test_correction_argument_validation():
    s = _corrected_scene(_RADIAL, _RATES)
    with pytest.raises(
        ValueError,
        match=r"image_radial_bspline_adjustments must have shape \(n_img, 2\)",
    ):
        _run(s, image_radial_bspline_adjustments=_RATES)
    with pytest.raises(
        ValueError, match=r"image_rolling_shutter_rates must have shape \(n_img, 3\)"
    ):
        _run(s, image_rolling_shutter_rates=_RADIAL)
    with pytest.raises(ValueError, match="one entry per camera"):
        _run(s, rolling_shutter_scanlines=["ROWS", "ROWS"])
    with pytest.raises(ValueError, match="ROWS"):
        _run(s, rolling_shutter_scanlines=["DIAGONAL"])
    with pytest.raises(ValueError, match="camera 0 has none"):
        _run(s, opt_image_rolling_shutter=True)
    with pytest.raises(ValueError, match="image 0: .*scanlines"):
        _run(s, image_rolling_shutter_rates=_RATES)
    with pytest.raises(ValueError, match=r"image_prior\['fixed'\] has no key 'radial'"):
        _run(s, image_prior={"fixed": {"radial": 0.1}})
    plain = _scene(n_img=10)
    with pytest.raises(
        ValueError, match="opt_image_radial_bspline .* camera 0 is SIMPLE_PINHOLE"
    ):
        _run(plain, opt_image_radial_bspline=True)
    with pytest.raises(
        ValueError, match="opt_image_rolling_shutter .* camera 0 is SIMPLE_PINHOLE"
    ):
        _run(plain, opt_image_rolling_shutter=True, rolling_shutter_scanlines=["ROWS"])
