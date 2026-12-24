# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bindings of the resection of stuck images,
``sfmtool.geometry.resect_stuck_images``, and the adjustment in passes,
``bundle_adjust_in_passes`` (``specs/core/geometry/bundle-adjustment.md``
§ "The resection of stuck images" and § "The passes"), on the synthetic
scene of ``test_bundle_adjust_solve_rust_bindings.py`` and on the seoul bull
ground truth ``_v02``.
"""

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import (
    Inclusion,
    RotQuaternion,
    bundle_adjust_in_passes,
    bundle_adjust_solve,
    median_noise,
    reprojection_residuals,
    resect_stuck_images,
)
from sfmtool.progress import Progress
from tests.conftest import SEOUL_BULL_DIR, cancel_as_called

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


def test_the_passes_hold_open_while_sigma_falls():
    """From a perturbed start with one loss scale, the first solve brings σ
    down to the noise, which holds the passes open for a second; letting σ
    fall by any amount, they settle after the first. The passes report the
    images they did not resect again, here none."""
    s = scene()
    perturb(s)
    held = bundle_adjust_in_passes(*args(s), loss_scale_sigmas=[8.0])
    assert held["end"] == "settled"
    assert len(held["passes"]) == 2
    first = held["passes"][0]
    assert first["sigma_px"] < 0.5 * first["solve_sigma_px"]
    assert all(p["not_resected_again"].tolist() == [] for p in held["passes"])
    free = bundle_adjust_in_passes(
        *args(s), loss_scale_sigmas=[8.0], settled_sigma_fall=1.0
    )
    assert free["end"] == "settled"
    assert len(free["passes"]) == 1


def test_one_pass_with_the_steps_off_is_one_plain_solve():
    """With one pass and no guard the call is one plain solve over the
    inclusion at the start's σ, bit for bit."""
    s = scene()
    perturb(s)
    out = bundle_adjust_in_passes(
        *args(s), max_passes=1, guard_sigmas=np.inf, consensus_start=False
    )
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


def test_the_set_aside_floor_keeps_the_observations_under_it():
    """Observations moved 6 px are mismatches at the default bound, 5σ, and
    stay in the solve under a floor of a sixtieth of the image."""
    s = scene()
    moved = 7 + 122 * np.arange(8)
    s["uv"][moved] += [6.0, 0.0]

    def set_aside(**kwargs):
        out = bundle_adjust_in_passes(*args(s), **kwargs)
        return np.flatnonzero(out["inclusion"].observations).tolist()

    assert set_aside() == moved.tolist()
    assert set_aside(set_aside_floor_fraction=1.0 / 60.0) == []


def test_the_passes_refuse_bad_input():
    s = scene(n_pt=40)
    cases = [
        ({"max_passes": 0}, "max_passes"),
        ({"set_aside_floor_fraction": -0.1}, "set_aside_floor_fraction"),
        ({"set_aside_floor_fraction": 1.5}, "set_aside_floor_fraction"),
        ({"settled_fraction": 2.0}, "settled_fraction"),
        ({"settled_sigma_fall": -0.1}, "settled_sigma_fall"),
        ({"resection": {"keep_fraction": 1.5}}, "keep_fraction"),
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
        (
            {"guard_spared": np.ones(len(s["uv"]) - 1, dtype=bool)},
            r"guard_spared must have shape \(n_obs,\)",
        ),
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


def test_resect_stuck_images_keeps_no_pose_that_leaves_the_image_stuck():
    """With every other observation of the displaced image scattered, the
    pose the resection finds fits about half of them: more than the pose the
    image had, but too few to free it, so it is not kept unless
    ``keep_fraction`` is lowered under that share."""
    s = scene()
    rows = np.flatnonzero(s["obs_image"] == 4)
    rng = np.random.default_rng(7)
    scattered = rows[::2]
    s["uv"][scattered] = rng.uniform([20, 20], [620, 460], size=(len(scattered), 2))
    displace(s, 4)
    inclusion, noise = _stuck_start(s)
    out = resect_stuck_images(*args(s), inclusion, noise)
    [r] = out["resected"]
    assert r["end"] == "still_stuck"
    assert r["inliers_before"] < r["inliers_after"]
    assert r["share_after"] < 0.6
    npt.assert_allclose(out["quaternions_wxyz"], s["quats"], rtol=0, atol=1e-15)
    lowered = resect_stuck_images(*args(s), inclusion, noise, keep_fraction=0.3)
    [r] = lowered["resected"]
    assert r["end"] == "kept"
    assert rotation_error_deg(lowered["quaternions_wxyz"], s, 4) < 0.1


def test_resect_stuck_images_refuses_bad_input():
    s = scene(n_pt=40)
    inclusion, noise = _stuck_start(s)
    with pytest.raises(ValueError, match="inlier_sigmas"):
        resect_stuck_images(*args(s), inclusion, noise, inlier_sigmas=0.0)
    with pytest.raises(ValueError, match="keep_fraction"):
        resect_stuck_images(*args(s), inclusion, noise, keep_fraction=-0.5)
    short = Inclusion(inclusion.observations, inclusion.points[:-1], inclusion.images)
    with pytest.raises(ValueError, match="points has 40 entries"):
        resect_stuck_images(*args(s), short, noise)
    progress = Progress()
    cancel_as_called(
        "resect_stuck_images",
        progress,
        lambda: resect_stuck_images(*args(s), inclusion, noise, progress=progress),
    )


def _seoul_bull_v02():
    """The seoul bull ground truth ``_v02`` as the adjustment bindings take
    it: its pixels, poses, points and every image's stored adjustments."""
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(
        SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    )
    xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64)
    at_infinity = xyzw[:, 3] == 0
    points = xyzw[:, :3].copy()
    points[~at_infinity] /= xyzw[~at_infinity, 3:4]
    adjustments = np.zeros((recon.image_count, 3))
    adjustments[:, 0] = recon.focal_adjustments
    adjustments[:, 1:] = recon.principal_point_adjustments_xy
    quats = np.asarray(recon.quaternions_wxyz, dtype=np.float64)
    positional = (
        list(recon.cameras),
        np.asarray(recon.camera_indexes, dtype=np.uint32),
        quats,
        np.asarray(recon.translations, dtype=np.float64),
        points,
        np.asarray(recon.keypoints_xy, dtype=np.float64),
        np.asarray(recon.track_image_indexes, dtype=np.uint32),
        np.asarray(recon.track_point_indexes, dtype=np.uint32),
    )
    keywords = {
        "point_at_infinity": at_infinity,
        "image_adjustments": adjustments,
        "image_radial_bspline_adjustments": np.asarray(
            recon.radial_bspline_adjustments, dtype=np.float64
        ),
        "image_rolling_shutter_rates": np.asarray(
            recon.rolling_shutter_rates_xyz, dtype=np.float64
        ),
        "rolling_shutter_scanlines": list(recon.rolling_shutter_scanlines),
    }
    return positional, keywords


def _matrix(q):
    return np.asarray(RotQuaternion.from_wxyz_array(q).to_rotation_matrix())


def _turned(q, axis, angle_deg):
    """The rotation ``q`` turned by ``angle_deg`` about ``axis``, as wxyz."""
    turn = RotQuaternion.from_axis_angle(np.asarray(axis), np.radians(angle_deg))
    m = np.asarray(turn.to_rotation_matrix()) @ _matrix(q)
    return np.asarray(RotQuaternion.from_rotation_matrix(m).to_wxyz_array())


def _relative_rotation_errors_deg(quats, reference):
    """Each image's rotation relative to image 0's, against the reference's."""
    base, base_ref = _matrix(quats[0]), _matrix(reference[0])
    errors = []
    for q, r in zip(quats, reference):
        est = _matrix(q) @ base.T
        truth = _matrix(r) @ base_ref.T
        cos = (np.trace(est @ truth.T) - 1) / 2
        errors.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(errors)


def test_passes_bring_back_displaced_images_of_a_ground_truth():
    """The seoul bull ground truth with every image but the first turned
    0.2° and three of them turned 20° and moved: the passes resect at least
    one of the three and settle with every image near the reference."""
    positional, keywords = _seoul_bull_v02()
    reference = positional[2]
    quats = reference.copy()
    trans = positional[3].copy()
    rng = np.random.default_rng(1)
    for i in range(1, len(quats)):
        quats[i] = _turned(quats[i], rng.normal(size=3), 0.2)
    displaced = [3, 8, 13]
    for i in displaced:
        centre = -_matrix(quats[i]).T @ trans[i]
        quats[i] = _turned(quats[i], [0.6, -0.5, 0.62], 20.0)
        trans[i] = -_matrix(quats[i]) @ (centre + [0.4, -0.3, 0.3])
    start = (*positional[:2], quats, trans, *positional[4:])

    out = bundle_adjust_in_passes(*start, **keywords)
    assert out["end"] == "settled"
    assert any(r["end"] == "kept" for p in out["passes"] for r in p["resected"])
    errors = _relative_rotation_errors_deg(out["solve"]["quaternions_wxyz"], reference)
    assert errors.max() < 0.15, errors


def test_the_consensus_start_sets_aside_moved_keypoints_before_the_first_solve():
    """With a quarter of the keypoints moved to random pixels, the consensus
    start sets most of them aside before the first solve and lowers the σ
    the first solve reads; ``consensus_start=False`` turns it off, and the
    first solve then reads σ over every observation."""
    s = scene()
    perturb(s)
    rng = np.random.default_rng(11)
    moved = np.flatnonzero(rng.random(len(s["uv"])) < 0.25)
    s["uv"][moved] = rng.random((len(moved), 2)) * [640.0, 480.0]
    on = bundle_adjust_in_passes(*args(s))
    start = on["consensus_start"]
    assert set(start) == {
        "start_sigma_px",
        "bounds_px",
        "sigma_px",
        "placed",
        "set_aside",
        "points_set_aside",
    }
    assert start["sigma_px"] < start["start_sigma_px"]
    # The first bound is five times the lower of the start's σ and the σ its
    # residuals' lower quartile reads, so no more than five times the σ.
    assert 0.0 < start["bounds_px"][0] <= 5.0 * start["start_sigma_px"]
    for key in ("placed", "set_aside", "points_set_aside"):
        assert start[key].dtype == np.int64
    named = np.isin(moved, start["set_aside"]).mean()
    assert named > 0.8, named
    assert on["passes"][0]["solve_sigma_px"] == start["sigma_px"]

    off = bundle_adjust_in_passes(*args(s), consensus_start=False)
    assert off["consensus_start"] is None
    assert off["passes"][0]["solve_sigma_px"] == start["start_sigma_px"]
    assert off["passes"][0]["observations"] == len(s["uv"])


def test_the_passes_report_the_pose_set_aside_observations_agree_on():
    """Image 6's observations of every other point are projected through its
    pose turned 2° about its centre: the passes set them aside and report the
    pose they agree on, with its fields as named; ``set_aside_poses=False``
    reports none and leaves the answer bit for bit the same."""
    s = scene()
    axis = np.array([0.2, 1.0, 0.3]) / np.linalg.norm([0.2, 1.0, 0.3])
    centre = -_matrix(s["truth_quats"][6]).T @ s["truth_trans"][6]
    r_other = _matrix(_turned(s["truth_quats"][6], axis, 2.0))
    t_other = -r_other @ centre
    rows = np.flatnonzero((s["obs_image"] == 6) & (s["obs_point"] % 2 == 0))
    rays = (r_other @ s["points"][s["obs_point"][rows]].T).T + t_other
    s["uv"][rows] = s["cam"].ray_to_pixel_batch(rays)
    perturb(s)

    on = bundle_adjust_in_passes(*args(s))
    reports = on["set_aside_poses"]
    flagged = [r for r in reports if r["other_pose"]]
    assert [r["image"] for r in flagged] == [6]
    r = flagged[0]
    assert set(r) == {
        "image",
        "set_aside",
        "correspondences",
        "included",
        "quaternion_wxyz",
        "translation",
        "agreeing",
        "included_agreeing",
        "rotation_deg",
        "centre_shift_depths",
        "other_pose",
    }
    assert r["set_aside"] == r["agreeing"] >= 0.9 * len(rows)
    assert r["included_agreeing"] == 0
    assert len(r["quaternion_wxyz"]) == 4 and len(r["translation"]) == 3
    assert abs(r["rotation_deg"] - 2.0) < 0.05, r["rotation_deg"]

    off = bundle_adjust_in_passes(*args(s), set_aside_poses=False)
    assert off["set_aside_poses"] == []
    for key in ("quaternions_wxyz", "translations", "points"):
        assert _bits(off["solve"][key]) == _bits(on["solve"][key])
