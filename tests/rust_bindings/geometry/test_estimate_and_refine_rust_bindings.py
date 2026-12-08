# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfmtool.geometry.estimate_and_refine_absolute_pose``: it equals the
estimator, the refiner and the residual kernel composed by hand, on a pinhole
and on a fisheye ground truth, and it refuses bad input (see
``specs/core/geometry/absolute-pose.md``)."""

import numpy as np
import pytest

from sfmtool.geometry import (
    estimate_absolute_pose,
    estimate_and_refine_absolute_pose,
    inlier_fraction,
    refine_absolute_pose,
    reprojection_residuals,
)
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
KERRY_V02 = KERRY_PARK_DIR / "kerry_park_ground_truth_v02.sfmr"


def _correspondences(recon, image):
    """One image's camera, observed pixels and world points, finite points
    only, with every fifth pixel moved 40 px so the consensus is a strict
    subset of the rows."""
    rows = np.nonzero(np.asarray(recon.track_image_indexes) == image)[0]
    points = np.asarray(recon.track_point_indexes)[rows]
    finite = ~np.asarray(recon.point_is_at_infinity)[points]
    rows, points = rows[finite], points[finite]
    uv = np.asarray(recon.keypoints_xy)[rows].astype(np.float64)
    uv[::5] += 40.0
    world = np.ascontiguousarray(np.asarray(recon.positions_xyzw)[points, :3])
    camera = recon.cameras[int(recon.camera_indexes[image])]
    return camera, uv, world


def _by_hand(camera, uv, world, *, seed=0, min_consensus=12, on_consensus=True):
    """The composition the function replaces: RANSAC P3P at 4 px, a consensus
    floor, the trimmed refinement (5 rounds keeping 0.6, 3 px), then the
    fraction of all the observations within 3 px."""
    ans = estimate_absolute_pose(uv, world, camera=camera, max_error_px=4.0, seed=seed)
    if ans is None:
        return None
    mask = np.asarray(ans["inliers"], dtype=bool)
    if int(mask.sum()) < min_consensus:
        return None
    keep = mask if on_consensus else np.ones(len(uv), dtype=bool)
    out = refine_absolute_pose(
        camera,
        np.ascontiguousarray(uv[keep]),
        np.ascontiguousarray(world[keep]),
        np.asarray(ans["quaternion_wxyz"]),
        np.asarray(ans["translation"]),
        5,
        0.6,
        3.0,
    )
    q = np.asarray(out["quaternion_wxyz"])
    t = np.asarray(out["translation"])
    n = len(uv)
    res = reprojection_residuals(
        camera,
        q[None, :],
        t[None, :],
        world,
        uv,
        np.zeros(n, np.uint32),
        np.arange(n, dtype=np.uint32),
        1e6,
    )
    return q, t, inlier_fraction(res, 3.0), mask


@pytest.fixture(
    scope="module", params=[BULL_V02, KERRY_V02], ids=["pinhole", "fisheye"]
)
def recon(request):
    return SfmrReconstruction.load(request.param)


@pytest.mark.parametrize("on_consensus", [True, False])
def test_equals_the_calls_composed_by_hand(recon, on_consensus):
    for image in (0, recon.image_count // 2):
        camera, uv, world = _correspondences(recon, image)
        out = estimate_and_refine_absolute_pose(
            camera, uv, world, seed=3, refine_on_consensus=on_consensus
        )
        q, t, fraction, mask = _by_hand(
            camera, uv, world, seed=3, on_consensus=on_consensus
        )
        # Equal to rounding, not bit for bit: `refine_absolute_pose` normalises
        # the quaternion it is handed, which the one call does not do.
        np.testing.assert_allclose(out["quaternion_wxyz"], q, rtol=0, atol=1e-10)
        np.testing.assert_allclose(out["translation"], t, rtol=0, atol=1e-10)
        assert out["inlier_fraction"] == fraction
        np.testing.assert_array_equal(out["consensus"], mask)
        # The moved pixels are outside the consensus and the rest mostly in it.
        assert not out["consensus"][::5].any()
        assert out["consensus"].sum() > 0.7 * len(uv)
        # The rotation is within 0.04 rad of the stored one: the moved pixels and
        # the per-image adjustments the shared camera leaves out move it.
        stored = np.asarray(recon.quaternions_wxyz)[image]
        assert abs(float(np.dot(out["quaternion_wxyz"], stored))) > np.cos(0.02)


def test_short_consensus_is_none_or_the_refined_initial_pose(recon):
    camera, uv, world = _correspondences(recon, 1)
    n = len(uv)
    assert estimate_and_refine_absolute_pose(camera, uv, world) is not None
    assert estimate_and_refine_absolute_pose(camera, uv, world, min_consensus=n) is None
    assert _by_hand(camera, uv, world, min_consensus=n) is None
    assert estimate_and_refine_absolute_pose(camera, uv[:2], world[:2]) is None

    q0 = np.asarray(recon.quaternions_wxyz)[1]
    t0 = np.asarray(recon.translations)[1]
    out = estimate_and_refine_absolute_pose(
        camera,
        uv,
        world,
        init_quaternions_wxyz=q0[None, :],
        init_translations=t0[None, :],
        min_consensus=n,
    )
    refined = refine_absolute_pose(camera, uv, world, q0, t0, 5, 0.6, 3.0)
    assert out["consensus"] is None
    np.testing.assert_array_equal(out["quaternion_wxyz"], refined["quaternion_wxyz"])
    np.testing.assert_array_equal(out["translation"], refined["translation"])
    assert out["inlier_fraction"] == refined["inlier_fraction"] > 0.5


def test_bad_input_raises(recon):
    camera, uv, world = _correspondences(recon, 0)
    q0 = np.asarray(recon.quaternions_wxyz)[:2]
    t0 = np.asarray(recon.translations)[:2]
    with pytest.raises(ValueError, match="uv has .* entries but points has"):
        estimate_and_refine_absolute_pose(camera, uv[:-1], world)
    with pytest.raises(ValueError, match=r"uv must have shape \(n, 2\)"):
        estimate_and_refine_absolute_pose(camera, world, world)
    with pytest.raises(ValueError, match=r"points must have shape \(n, 3\)"):
        estimate_and_refine_absolute_pose(camera, uv, uv)
    bad_uv = uv.copy()
    bad_uv[4, 0] = np.nan
    with pytest.raises(ValueError, match=r"uv\[4\] is not finite"):
        estimate_and_refine_absolute_pose(camera, bad_uv, world)
    bad_world = world.copy()
    bad_world[7, 2] = np.inf
    with pytest.raises(ValueError, match=r"points\[7\] is not finite"):
        estimate_and_refine_absolute_pose(camera, uv, bad_world)
    with pytest.raises(ValueError, match="must be given together"):
        estimate_and_refine_absolute_pose(camera, uv, world, init_quaternions_wxyz=q0)
    with pytest.raises(ValueError, match="has 2 rows but init_translations has 1"):
        estimate_and_refine_absolute_pose(
            camera, uv, world, init_quaternions_wxyz=q0, init_translations=t0[:1]
        )
    bad_t = t0.copy()
    bad_t[1, 1] = np.nan
    with pytest.raises(ValueError, match="initial pose 1 is not finite"):
        estimate_and_refine_absolute_pose(
            camera, uv, world, init_quaternions_wxyz=q0, init_translations=bad_t
        )
