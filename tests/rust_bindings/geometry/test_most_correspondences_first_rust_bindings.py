# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Resecting images most correspondences first
(``sfmtool.geometry.resect_images_most_correspondences_first``; see
``specs/core/geometry/most-correspondences-first-resection.md``).

The binding is compared, bit for bit, with the loop of
``specs/core/geometry/reconstruction-growth.md`` § "A loop written from the
pieces" written in Python on the growth step bindings and ``resect_pose``,
with the call's floor, gate, set-aside images and limit, on the observations
of one camera of a pinhole and a fisheye ground truth, poses held as
quaternions.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    count_observations_of_finite_points,
    gather_image_correspondences,
    resect_images_most_correspondences_first,
    resect_pose,
    triangulate_unplaced_points,
)
from sfmtool.matching import ClusterCovisibility
from sfmtool.progress import Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
KERRY_V02 = KERRY_PARK_DIR / "kerry_park_ground_truth_v02.sfmr"


class _Scene:
    """The observations of one camera of a ground truth, three of its images
    posed at their true poses, and the points those three place."""

    def __init__(self, path):
        recon = SfmrReconstruction.load(path)
        camera_of_image = np.asarray(recon.camera_indexes)
        obs_c = np.asarray(recon.track_point_indexes)
        obs_i = np.asarray(recon.track_image_indexes)
        keep = camera_of_image[obs_i] == 0
        self.obs_c = np.ascontiguousarray(obs_c[keep])
        self.obs_i = np.ascontiguousarray(obs_i[keep])
        self.u = np.ascontiguousarray(
            np.asarray(recon.keypoints_xy)[keep], dtype=np.float64
        )
        self.cam = recon.cameras[0]
        self.n_img = recon.image_count
        self.n_cl = recon.point_count
        images = np.flatnonzero(camera_of_image == 0)
        self.images = images
        self.posed = np.zeros(self.n_img, bool)
        self.posed[images[:3]] = True
        self.quats = np.ascontiguousarray(recon.quaternions_wxyz).copy()
        self.tvec = np.ascontiguousarray(recon.translations).copy()
        self.quats[~self.posed] = [1.0, 0.0, 0.0, 0.0]
        self.tvec[~self.posed] = 0.0
        out = triangulate_unplaced_points(
            self.cam,
            self.obs_c,
            self.obs_i,
            self.u,
            self.quats,
            self.tvec,
            self.posed,
            np.full((self.n_cl, 3), np.nan),
            point_at_infinity=np.zeros(self.n_cl, bool),
        )
        self.pts = out["points"]
        self.flags = out["point_at_infinity"]
        # Covisibility over the observations' clusters, which are contiguous
        # runs of nondecreasing point indexes.
        starts = np.zeros(self.n_cl + 1, np.uint32)
        np.add.at(starts, self.obs_c + 1, 1)
        self.covisibility = ClusterCovisibility.from_arrays(
            np.cumsum(starts).astype(np.uint32), self.obs_i, self.n_img
        )


@pytest.fixture(
    scope="module", params=[BULL_V02, KERRY_V02], ids=["pinhole", "fisheye"]
)
def scene(request):
    return _Scene(request.param)


def _bits(a):
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    return a.dtype.str, a.shape, a.tobytes()


def _reference(
    sc,
    *,
    images=None,
    accepted=(),
    max_resected=None,
    min_correspondences=8,
    accept_gate=0.35,
    max_init_poses=3,
    covisibility=None,
):
    """The loop written from the steps: count, choose, floor, gather, resect,
    gate, pose and triangulate, until the limit or the floor."""
    quats, tvec = sc.quats.copy(), sc.tvec.copy()
    posed, pts, flags = sc.posed.copy(), sc.pts.copy(), sc.flags.copy()
    candidate = ~posed if images is None else images & ~posed
    gate = list(accepted)
    resected, fractions, rejected = [], [], []
    limit_reached = False
    while True:
        if max_resected is not None and len(resected) >= max_resected:
            limit_reached = True
            break
        cnt = count_observations_of_finite_points(
            sc.obs_c,
            sc.obs_i,
            pts,
            sc.n_img,
            point_at_infinity=flags,
            images=candidate,
        )
        i = int(np.argmax(cnt))
        if cnt[i] == 0 or cnt[i] < min_correspondences:
            break
        candidate[i] = False
        g = gather_image_correspondences(
            i, sc.obs_c, sc.obs_i, sc.u, pts, point_at_infinity=flags
        )
        inits = {}
        if max_init_poses > 0:
            posed_images = np.flatnonzero(posed).astype(np.uint32)
            chosen = []
            if covisibility is not None:
                chosen = list(
                    covisibility.rank_by_covisibility(i, posed_images)[:max_init_poses]
                )
            if not chosen:
                chosen = list(posed_images[:1])
            inits = {
                "init_quaternions_wxyz": quats[chosen],
                "init_translations": tvec[chosen],
            }
        found = resect_pose(sc.cam, g["uv"], g["points"], **inits)
        if found is None or (
            gate and found["inlier_fraction"] < accept_gate * np.median(gate)
        ):
            rejected.append(i)
            continue
        gate.append(found["inlier_fraction"])
        resected.append(i)
        fractions.append(found["inlier_fraction"])
        quats[i], tvec[i], posed[i] = (
            found["quaternion_wxyz"],
            found["translation"],
            True,
        )
        out = triangulate_unplaced_points(
            sc.cam,
            sc.obs_c,
            sc.obs_i,
            sc.u,
            quats,
            tvec,
            posed,
            pts,
            point_at_infinity=flags,
        )
        pts, flags = out["points"], out["point_at_infinity"]
    return {
        "quaternions_wxyz": quats,
        "translations": tvec,
        "posed": posed,
        "points": pts,
        "point_at_infinity": flags,
        "resected": resected,
        "inlier_fractions": fractions,
        "rejected": rejected,
        "limit_reached": limit_reached,
    }


def _call(sc, **kw):
    return resect_images_most_correspondences_first(
        sc.cam,
        sc.obs_c,
        sc.obs_i,
        sc.u,
        sc.quats,
        sc.tvec,
        sc.posed,
        sc.pts,
        point_at_infinity=sc.flags,
        **kw,
    )


def _assert_same(got, want):
    assert list(got["resected"]) == want["resected"]
    assert list(got["inlier_fractions"]) == want["inlier_fractions"]
    assert list(got["rejected"]) == want["rejected"]
    assert got["limit_reached"] == want["limit_reached"]
    for key in ("quaternions_wxyz", "translations", "posed", "points"):
        assert _bits(got[key]) == _bits(want[key]), key
    assert _bits(got["point_at_infinity"]) == _bits(want["point_at_infinity"])


def test_the_binding_equals_the_loop_written_from_the_steps(scene):
    sc = scene
    before = [_bits(a) for a in (sc.quats, sc.tvec, sc.posed, sc.pts, sc.flags)]

    # Every image, with the neighbours' poses for a failed RANSAC.
    got = _call(sc, covisibility=sc.covisibility)
    want = _reference(sc, covisibility=sc.covisibility)
    _assert_same(got, want)
    # Every image of the camera is posed, each fitting most of its
    # correspondences.
    assert got["posed"][sc.images].all()
    assert min(got["inlier_fractions"]) > 0.5
    # No argument changed.
    after = [_bits(a) for a in (sc.quats, sc.tvec, sc.posed, sc.pts, sc.flags)]
    assert after == before

    # A limit, a mask that leaves an image out, and no initial poses.
    images = np.ones(sc.n_img, bool)
    left_out = int(sc.images[-1])
    images[left_out] = False
    options = {"max_resected": len(sc.images) // 3, "max_init_poses": 0}
    limited = _call(sc, images=images, **options)
    _assert_same(limited, _reference(sc, images=images, **options))
    assert limited["limit_reached"]
    assert len(limited["resected"]) == len(sc.images) // 3
    assert left_out not in list(limited["resected"])

    # A gate at the median of the fractions accepted above sets images aside;
    # each is tried once.
    accepted = [float(np.median(got["inlier_fractions"]))]
    options = {"accept_gate": 1.0, "min_correspondences": 12}
    gated = _call(sc, accepted_inlier_fractions=np.asarray(accepted), **options)
    _assert_same(gated, _reference(sc, accepted=accepted, **options))
    assert not gated["limit_reached"]
    assert len(gated["rejected"]) > 0
    assert len(set(gated["rejected"])) == len(gated["rejected"])


def test_refused_input_and_a_cancel_raise(scene):
    sc = scene
    with pytest.raises(ValueError, match="posed"):
        resect_images_most_correspondences_first(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.posed[:-1], sc.pts
        )
    quats = sc.quats.copy()
    quats[sc.images[0]] *= 2.0
    with pytest.raises(ValueError, match="not a rotation"):
        resect_images_most_correspondences_first(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, quats, sc.tvec, sc.posed, sc.pts
        )
    with pytest.raises(ValueError, match="accept_gate"):
        _call(sc, accept_gate=-1.0)
    with pytest.raises(ValueError, match="accepted"):
        _call(sc, accepted_inlier_fractions=np.array([2.0]))
    other = ClusterCovisibility.from_arrays(
        np.array([0, 2], np.uint32), np.array([0, 1], np.uint32), 2
    )
    with pytest.raises(ValueError, match="covisibility"):
        _call(sc, covisibility=other)
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        _call(sc, progress=progress)
