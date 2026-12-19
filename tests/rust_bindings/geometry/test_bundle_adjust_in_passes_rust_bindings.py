# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bindings of the resection of stuck images,
``sfmtool.geometry.resect_stuck_images``, and the adjustment in passes,
``bundle_adjust_in_passes`` (``specs/core/geometry/bundle-adjustment.md``
§ "The resection of stuck images" and § "The passes"), on the synthetic
scene of ``test_bundle_adjust_solve_rust_bindings.py``.
"""

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import (
    Inclusion,
    bundle_adjust_in_passes,
    bundle_adjust_solve,
    median_noise,
    reprojection_residuals,
    resect_stuck_images,
)
from sfmtool.progress import Progress
from tests.conftest import cancel_as_called

from .test_bundle_adjust_solve_rust_bindings import (
    N_IMG,
    args,
    displace,
    perturb,
    rotation_error_deg,
    scene,
)

EXCLUDED = 2
STUCK = 1


def _bits(a):
    return np.ascontiguousarray(a).tobytes()


def test_the_passes_bring_a_stuck_image_back():
    """An image 20° and 1.4 units off is classed stuck by the first pass,
    resected by the second, and solved with the rest."""
    s = scene()
    perturb(s)
    displace(s, 4)
    assert rotation_error_deg(s["quats"], s, 4) > 19.0
    out = bundle_adjust_in_passes(*args(s))
    assert out["end"] == "settled"
    passes = out["passes"]
    assert passes[0]["stuck"].tolist() == [4]
    assert passes[0]["resected"] == []
    resected = passes[1]["resected"]
    assert [(r["image"], r["end"]) for r in resected] == [(4, "kept")]
    assert resected[0]["inliers_after"] > resected[0]["inliers_before"]
    assert passes[1]["stuck"].tolist() == []
    assert np.all(out["inclusion"].images == 0)
    solve = out["solve"]
    # The answer is the one the passes give from the true state, which the
    # pixel noise puts up to 0.07° off the true poses.
    truth = bundle_adjust_in_passes(*args(scene()))["solve"]
    from_truth = dict(s, truth_quats=truth["quaternions_wxyz"])
    gap = max(
        rotation_error_deg(solve["quaternions_wxyz"], from_truth, i)
        for i in range(N_IMG)
    )
    assert gap < 0.005, gap
    assert rotation_error_deg(solve["quaternions_wxyz"], s, 4) < 0.1
    # The state is the last solve's, and the arguments are unchanged.
    assert len(solve["kept"]) == passes[-1]["solved_over"]
    assert rotation_error_deg(s["quats"], s, 4) > 19.0


def test_the_option_dicts_reach_the_steps():
    """A share bar of 0 in ``classes`` classes no image stuck."""
    s = scene()
    perturb(s)
    displace(s, 4)
    default = bundle_adjust_in_passes(*args(s), max_passes=1)
    assert default["passes"][0]["stuck"].tolist() == [4]
    assert default["end"] == "pass_limit"
    never = bundle_adjust_in_passes(
        *args(s),
        max_passes=1,
        classes={"stuck_fraction": 0.0, "leave_stuck_fraction": 0.0},
    )
    assert never["passes"][0]["stuck"].tolist() == []


def test_one_pass_with_the_steps_off_is_one_plain_solve():
    """With one pass and no guard the call is one plain solve over the
    inclusion at the start's σ, bit for bit."""
    s = scene()
    perturb(s)
    out = bundle_adjust_in_passes(*args(s), max_passes=1, guard_sigmas=np.inf)
    first = out["passes"][0]
    assert first["loss_scale_sigmas"] == 40.0
    solve = bundle_adjust_solve(
        *args(s),
        np.ones(len(s["uv"]), dtype=bool),
        first["solve_sigma_px"],
        40.0,
    )
    for key in ("quaternions_wxyz", "translations", "points", "residual_norms"):
        assert _bits(out["solve"][key]) == _bits(solve[key]), key
    assert np.array_equal(out["solve"]["kept"], solve["kept"])


def test_excluded_observations_and_points_are_never_re_admitted():
    """What the caller excludes stays excluded and out of every solve, though
    it fits: that is how a hand edit survives the passes."""
    s = scene()
    perturb(s)
    n_obs, n_pt = len(s["uv"]), len(s["points"])
    observations = np.zeros(n_obs, dtype=np.uint8)
    excluded_obs = np.arange(0, n_obs, 7)
    observations[excluded_obs] = EXCLUDED
    points = np.zeros(n_pt, dtype=np.uint8)
    points[3] = EXCLUDED
    start = Inclusion(observations, points, np.zeros(N_IMG, dtype=np.uint8))
    out = bundle_adjust_in_passes(*args(s), inclusion=start)
    after = out["inclusion"]
    assert np.all(after.observations[excluded_obs] == EXCLUDED)
    assert after.points[3] == EXCLUDED
    kept = set(out["solve"]["kept"].tolist())
    assert kept.isdisjoint(excluded_obs.tolist())
    assert kept.isdisjoint(np.flatnonzero(s["obs_point"] == 3).tolist())
    # They fit: the solve's residuals put them within the noise.
    assert np.median(out["solve"]["residual_norms"][excluded_obs]) < 1.0


def test_nothing_to_measure_ends_degenerate_with_no_solve():
    s = scene(n_pt=40)
    nothing = Inclusion(
        np.full(len(s["uv"]), EXCLUDED, dtype=np.uint8),
        np.zeros(len(s["points"]), dtype=np.uint8),
        np.zeros(N_IMG, dtype=np.uint8),
    )
    out = bundle_adjust_in_passes(*args(s), inclusion=nothing)
    assert out["end"] == "degenerate"
    assert out["solve"] is None
    assert out["passes"] == []
    assert out["inclusion"] == nothing


def test_the_passes_refuse_bad_input():
    s = scene(n_pt=40)
    cases = [
        ({"max_passes": 0}, "max_passes"),
        ({"settled_fraction": 2.0}, "settled_fraction"),
        ({"loss_scale_sigmas": []}, "loss_scale_sigmas"),
        ({"loss_scale_sigmas": [40.0, -1.0]}, "loss_scale_sigmas"),
        ({"guard_sigmas": 0.0}, "guard_sigmas"),
        ({"classes": {"bogus": 1}}, "classes has no key 'bogus'"),
        ({"mismatch": {"readmit_sigmas": "x"}}, r"mismatch\['readmit_sigmas'\]"),
        ({"tracks": {"readmit_sigmas": 9.0}}, "readmit_sigmas"),
        ({"resection": {"inlier_sigmas": 0.0}}, "inlier_sigmas"),
        ({"noise": {"min_image_observations": -1}}, "min_image_observations"),
        (
            {"inclusion": Inclusion.everything(len(s["uv"]), 3, N_IMG)},
            "inclusion.points has 3 entries",
        ),
        ({"opt_k1": True}, "opt_k1 requires"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            bundle_adjust_in_passes(*args(s), **kwargs)


def test_a_cancel_raises_interrupted_error():
    s = scene(n_pt=40)
    progress = Progress()
    ended = cancel_as_called(
        "bundle_adjust_in_passes",
        progress,
        lambda: bundle_adjust_in_passes(*args(s), progress=progress),
    )
    assert ended == ["c_exception"]


def _stuck_start(s):
    """Image 4 classed stuck, and the noise of the residuals at the state."""
    residuals = reprojection_residuals(s["cam"], *args(s)[2:])
    norms = np.linalg.norm(residuals, axis=1)
    images = np.zeros(N_IMG, dtype=np.uint8)
    images[4] = STUCK
    inclusion = Inclusion(
        np.zeros(len(s["uv"]), np.uint8), np.zeros(len(s["points"]), np.uint8), images
    )
    noise = median_noise(norms, s["obs_image"], s["obs_point"], inclusion, 0.01)
    return inclusion, noise


def test_resect_stuck_images_keeps_a_pose_that_fits_more():
    s = scene()
    displace(s, 4)
    inclusion, noise = _stuck_start(s)
    out = resect_stuck_images(*args(s), inclusion, noise)
    [r] = out["resected"]
    assert (r["image"], r["end"]) == (4, "kept")
    assert r["inliers_before"] < r["inliers_after"] == r["observations"]
    assert r["share_after"] == pytest.approx(r["inliers_after"] / r["observations"])
    assert rotation_error_deg(out["quaternions_wxyz"], s, 4) < 0.1
    # Only the stuck image moved, and the arguments are unchanged.
    others = np.arange(N_IMG) != 4
    # The binding normalises each rotation it reads, which can change a last
    # bit.
    npt.assert_allclose(
        out["quaternions_wxyz"][others], s["quats"][others], rtol=0, atol=1e-15
    )
    assert _bits(out["translations"][others]) == _bits(s["trans"][others])
    assert rotation_error_deg(s["quats"], s, 4) > 19.0
    # Under a floor past its correspondences it is not attempted.
    floor = resect_stuck_images(
        *args(s), inclusion, noise, min_consensus=r["correspondences"] + 1
    )
    [r] = floor["resected"]
    assert r["end"] == "too_few_correspondences"
    assert r["inliers_after"] is None
    npt.assert_allclose(floor["quaternions_wxyz"], s["quats"], rtol=0, atol=1e-15)


def test_resect_stuck_images_refuses_bad_input():
    s = scene(n_pt=40)
    inclusion, noise = _stuck_start(s)
    with pytest.raises(ValueError, match="inlier_sigmas"):
        resect_stuck_images(*args(s), inclusion, noise, inlier_sigmas=0.0)
    short = Inclusion(inclusion.observations, inclusion.points[:-1], inclusion.images)
    with pytest.raises(ValueError, match="points has 40 entries"):
        resect_stuck_images(*args(s), short, noise)
    progress = Progress()
    cancel_as_called(
        "resect_stuck_images",
        progress,
        lambda: resect_stuck_images(*args(s), inclusion, noise, progress=progress),
    )
