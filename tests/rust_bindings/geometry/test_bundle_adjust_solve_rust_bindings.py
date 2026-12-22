# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the plain solve's binding, ``sfmtool.geometry.bundle_adjust_solve``
(``specs/core/geometry/bundle-adjustment.md`` § "The plain solve").

The synthetic scene is the one the Rust tests of the passes use: ten images on
an arc about a cloud of points, every point observed wherever it lands in an
image, with uniform pixel noise. Canonical convention: the camera looks along
−Z. ``test_bundle_adjust_in_passes_rust_bindings.py`` reads the scene from
here.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    CameraIntrinsics,
    Inclusion,
    bundle_adjust,
    bundle_adjust_solve,
)
from sfmtool.progress import Progress
from tests.conftest import cancel_as_called

N_IMG = 10


def _camera():
    return CameraIntrinsics.from_dict(
        {
            "model": "SIMPLE_PINHOLE",
            "width": 640,
            "height": 480,
            "parameters": {
                "focal_length": 500.0,
                "principal_point_x": 320.0,
                "principal_point_y": 240.0,
            },
        }
    )


def _rotation(axis_angle):
    """Rodrigues: the rotation matrix of an axis-angle vector."""
    theta = np.linalg.norm(axis_angle)
    if theta < 1e-15:
        return np.eye(3)
    k = axis_angle / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)


def _quat_wxyz(m):
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    return np.array(
        [
            w,
            (m[2, 1] - m[1, 2]) / (4 * w),
            (m[0, 2] - m[2, 0]) / (4 * w),
            (m[1, 0] - m[0, 1]) / (4 * w),
        ]
    )


def _matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def scene(n_pt=150, noise_px=0.3, seed=3):
    """Ten images on an arc 7 units from a cloud of ``n_pt`` points, each
    point observed wherever it projects into an image, with uniform noise of
    ``±noise_px`` on each axis. ``truth_*`` hold the poses the pixels were
    projected from; the state arrays start there."""
    rng = np.random.default_rng(seed)
    cam = _camera()
    rots, trans = [], []
    for i in range(N_IMG):
        ang = 0.12 * (i - (N_IMG - 1) / 2)
        c = np.array([7.0 * np.sin(ang), 0.4 * rng.uniform(-1, 1), 7.0 * np.cos(ang)])
        z = c / np.linalg.norm(c)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        r = np.stack([x, np.cross(z, x), z])
        rots.append(r)
        trans.append(-r @ c)
    points = rng.uniform(-1, 1, size=(n_pt, 3)) * [1.6, 1.2, 1.2]
    rays, oi, op = [], [], []
    for p in range(n_pt):
        for i in range(N_IMG):
            c = rots[i] @ points[p] + trans[i]
            if c[2] < -0.5:
                rays.append(c)
                oi.append(i)
                op.append(p)
    uv = cam.ray_to_pixel_batch(np.array(rays))
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
    uv = uv[inside] + rng.uniform(-noise_px, noise_px, size=(int(inside.sum()), 2))
    quats = np.array([_quat_wxyz(r) for r in rots])
    return {
        "cam": cam,
        "quats": quats.copy(),
        "trans": np.array(trans),
        "points": points.copy(),
        "uv": uv,
        "obs_image": np.array(oi, dtype=np.uint32)[inside],
        "obs_point": np.array(op, dtype=np.uint32)[inside],
        "truth_quats": quats,
        "truth_trans": np.array(trans),
    }


def perturb(s, seed=5):
    """Every image but the first turned by up to 0.3° and moved by up to 0.02
    units, every point moved by up to 0.01."""
    rng = np.random.default_rng(seed)
    for i in range(1, N_IMG):
        turn = _rotation(rng.uniform(-1, 1, 3) * np.radians(0.3))
        s["quats"][i] = _quat_wxyz(turn @ _matrix(s["quats"][i]))
        s["trans"][i] += rng.uniform(-1, 1, 3) * 0.02
    s["points"] += rng.uniform(-1, 1, s["points"].shape) * 0.01


def displace(s, i):
    """Image ``i`` turned by 20° and moved about 1.4 units off its pose."""
    axis = np.array([0.6, -0.5, 0.62]) / np.linalg.norm([0.6, -0.5, 0.62])
    turn = _rotation(axis * np.radians(20))
    s["quats"][i] = _quat_wxyz(turn @ _matrix(s["quats"][i]))
    s["trans"][i] += [1.0, -0.6, 0.8]


def rotation_error_deg(quats, s, i):
    """The angle between image ``i``'s rotation relative to image 0 in
    ``quats`` and its true one: free of the gauge's rotation."""
    est = _matrix(quats[i]) @ _matrix(quats[0]).T
    truth = _matrix(s["truth_quats"][i]) @ _matrix(s["truth_quats"][0]).T
    cos = (np.trace(est @ truth.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def args(s):
    """The positional arguments every adjustment binding starts with."""
    return (
        [s["cam"]],
        np.zeros(N_IMG, dtype=np.uint32),
        s["quats"],
        s["trans"],
        s["points"],
        s["uv"],
        s["obs_image"],
        s["obs_point"],
    )


def _solve(s, included=None, sigma_px=0.2, loss_scale_sigmas=5.0, **kw):
    if included is None:
        included = np.ones(len(s["uv"]), dtype=bool)
    return bundle_adjust_solve(*args(s), included, sigma_px, loss_scale_sigmas, **kw)


def _bits(a):
    return np.ascontiguousarray(a).tobytes()


def test_everything_included_is_the_one_round_kernel_bit_for_bit():
    """With every observation included and no guard, the plain solve is the
    kernel's one-round schedule ``(inf, loss_scale_sigmas * sigma_px)`` at a
    ``min_track`` of one, on every output, as the Rust parity test asserts."""
    s = scene()
    perturb(s)
    solve = _solve(s, sigma_px=0.25, loss_scale_sigmas=4.0)
    kernel = bundle_adjust(
        *args(s), schedule=[(np.inf, 0.25 * 4.0)], min_track=1, max_iters=60
    )
    for key in (
        "quaternions_wxyz",
        "translations",
        "points",
        "residual_norms",
        "point_at_infinity",
        "image_adjustments",
        "image_radial_bspline_adjustments",
        "image_rolling_shutter_rates",
    ):
        assert _bits(solve[key]) == _bits(kernel[key]), key
    assert solve["cameras"][0].to_dict() == kernel["cameras"][0].to_dict()
    assert solve["free_point_decision"] == kernel["free_point_decision"]
    assert solve["rounds"] == kernel["rounds"]
    assert solve["image_priors"] == kernel["image_priors"]
    # The solve moved the state, so the comparison compares a solve.
    assert not np.array_equal(solve["quaternions_wxyz"], s["quats"])
    # Every observation projects, so the solve ran over every one.
    assert np.array_equal(solve["kept"], np.arange(len(s["uv"])))


def test_left_out_observations_are_not_solved_over_but_are_measured():
    """An observation ``included`` leaves out is not in ``kept``, and its
    residual norm is still reported at the state returned."""
    s = scene()
    perturb(s)
    included = np.ones(len(s["uv"]), dtype=bool)
    left_out = np.flatnonzero(s["obs_image"] == 3)[::2]
    included[left_out] = False
    out = _solve(s, included)
    assert np.array_equal(out["kept"], np.flatnonzero(included))
    assert np.all(np.isfinite(out["residual_norms"][left_out]))
    assert np.median(out["residual_norms"][left_out]) < 1.0
    # The arguments are not changed.
    assert np.array_equal(included[left_out], np.zeros(len(left_out), dtype=bool))


def test_the_guard_sets_aside_a_far_residual_for_the_solve():
    """An included observation 100 px off is left out at a guard of 20σ and
    solved over with no guard."""
    s = scene()
    far = 17
    s["uv"][far] += 100.0
    guarded = _solve(s, guard_sigmas=20.0)
    assert far not in guarded["kept"]
    assert len(guarded["kept"]) == len(s["uv"]) - 1
    unguarded = _solve(s)
    assert far in unguarded["kept"]


def test_the_guard_spares_what_guard_spared_marks():
    """An observation the guard would leave out is solved over where
    ``guard_spared`` marks it, and is then the unguarded solve's."""
    s = scene()
    far = 17
    s["uv"][far] += 100.0
    spared = np.zeros(len(s["uv"]), dtype=bool)
    spared[far] = True
    sparing = _solve(s, guard_sigmas=20.0, guard_spared=spared)
    assert np.array_equal(sparing["kept"], np.arange(len(s["uv"])))
    unguarded = _solve(s)
    assert _bits(sparing["quaternions_wxyz"]) == _bits(unguarded["quaternions_wxyz"])
    assert _bits(sparing["residual_norms"]) == _bits(unguarded["residual_norms"])


def test_an_inclusion_gives_the_solve_its_set():
    """``Inclusion.included_observations`` is the ``included`` mask: an
    excluded point takes its observations out of the solve."""
    s = scene()
    n_obs, n_pt = len(s["uv"]), len(s["points"])
    points = np.zeros(n_pt, dtype=np.uint8)
    points[5] = 2
    inclusion = Inclusion(
        np.zeros(n_obs, dtype=np.uint8), points, np.zeros(N_IMG, np.uint8)
    )
    included = inclusion.included_observations(s["obs_point"])
    assert np.array_equal(included, s["obs_point"] != 5)
    out = _solve(s, included)
    assert set(out["kept"]) == set(np.flatnonzero(s["obs_point"] != 5))


def test_too_few_observations_exit_degenerate():
    s = scene()
    out = _solve(s, min_obs=len(s["uv"]) + 1)
    assert out["kept"] is None
    assert np.all(np.isinf(out["residual_norms"]))
    # The state passes through, each rotation normalised as it is read.
    np.testing.assert_allclose(out["quaternions_wxyz"], s["quats"], rtol=0, atol=1e-15)
    assert np.array_equal(out["points"], s["points"])


def test_input_errors_raise_value_error():
    s = scene(n_pt=40)
    n_obs = len(s["uv"])
    with pytest.raises(ValueError, match="included"):
        _solve(s, np.ones(n_obs - 1, dtype=bool))
    with pytest.raises(ValueError, match="sigma_px"):
        _solve(s, sigma_px=0.0)
    with pytest.raises(ValueError, match="loss_scale_sigmas"):
        _solve(s, loss_scale_sigmas=np.nan)
    with pytest.raises(ValueError, match="guard_sigmas"):
        _solve(s, guard_sigmas=0.0)
    with pytest.raises(ValueError, match=r"guard_spared must have shape \(n_obs,\)"):
        _solve(s, guard_spared=np.ones(n_obs - 1, dtype=bool))
    with pytest.raises(ValueError, match="opt_k1 requires"):
        _solve(s, opt_k1=True)
    with pytest.raises(ValueError, match="obs_point index"):
        bad = dict(s, obs_point=np.full(n_obs, 10_000, dtype=np.uint32))
        _solve(bad)


def test_a_cancel_during_the_solve_raises_interrupted_error():
    """A cancel the solve heeds raises ``InterruptedError`` rather than
    returning the state it reached."""
    s = scene(n_pt=40)
    progress = Progress()
    ended = cancel_as_called(
        "bundle_adjust_solve", progress, lambda: _solve(s, progress=progress)
    )
    assert ended == ["c_exception"]
