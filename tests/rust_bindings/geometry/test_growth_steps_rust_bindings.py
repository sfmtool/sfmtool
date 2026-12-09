# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The steps reconstruction growth is built from
(``sfmtool.geometry.count_observations_of_finite_points``,
``gather_image_correspondences``, ``pose_inlier_fraction`` and
``triangulate_unplaced_points``; see
``specs/core/geometry/reconstruction-growth.md`` § "Steps").

Each step is compared, bit for bit, with the NumPy lines it replaces in a
growth loop written in Python, on the observations, poses and points of a
pinhole and a fisheye ground truth. The reference functions below are those
lines, with a pose held as a quaternion where the loop they come from holds a
rotation vector.

The reference lines read a row as unplaced with ``np.isnan``, and the steps
read it as unplaced when its first coordinate is not finite, which a NaN or
an infinity is. The two agree here because the points of these scenes hold no
infinite value: every row is a ground-truth position or direction, or NaN.
``test_an_infinite_row_is_unplaced`` covers the row on which they differ.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    count_observations_of_finite_points,
    gather_image_correspondences,
    inlier_fraction,
    pose_inlier_fraction,
    reprojection_residuals,
    resect_pose,
    triangulate_unplaced_points,
)
from sfmtool.reconstruction import SfmrReconstruction, triangulate_points
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
KERRY_V02 = KERRY_PARK_DIR / "kerry_park_ground_truth_v02.sfmr"


# ── The NumPy a growth loop runs for each step ─────────────────────────────


def _ref_counts(obs_c, obs_i, pts, posed, n_img):
    cand = ~posed[obs_i] & ~np.isnan(pts[obs_c, 0])
    return np.bincount(obs_i[cand], minlength=n_img)


def _ref_gather(obs_c, obs_i, u, pts, i):
    s = (obs_i == i) & ~np.isnan(pts[obs_c, 0])
    return np.flatnonzero(s), u[s], pts[obs_c[s]]


def _ref_inlier_fraction(cam, q, t, x_pts, uv, threshold_px=3.0):
    n = len(uv)
    res = reprojection_residuals(
        cam,
        q[None, :],
        np.ascontiguousarray(t, dtype=np.float64)[None, :],
        np.ascontiguousarray(x_pts, dtype=np.float64),
        np.ascontiguousarray(uv, dtype=np.float64),
        np.zeros(n, np.uint32),
        np.arange(n, dtype=np.uint32),
        1e6,
    )
    return inlier_fraction(res, threshold_px)


def _ref_triangulate_fill(obs_c, obs_i, u, quats, tvec, posed, n_cl, cam, fill):
    sel = posed[obs_i]
    missing = np.isnan(fill[:, 0])
    sel = sel & missing[obs_c]
    # An unposed image's pose row is not a pose, so it is replaced by the
    # identity: the binding checks every quaternion it is handed.
    q = np.zeros((len(posed), 4))
    q[:, 0] = 1.0
    q[posed] = quats[posed]
    out = triangulate_points(
        uv=np.ascontiguousarray(u[sel], dtype=np.float64),
        obs_image=np.ascontiguousarray(obs_i[sel], dtype=np.uint32),
        obs_point=np.ascontiguousarray(obs_c[sel], dtype=np.uint32),
        camera=cam,
        quaternions_wxyz=q,
        translations=np.ascontiguousarray(tvec, dtype=np.float64),
        n_points=int(n_cl),
    )
    pts = np.ascontiguousarray(np.asarray(out["xyzw"])[:, :3])
    fill[missing] = pts[missing]
    return fill


# ── Data ───────────────────────────────────────────────────────────────────


class _Scene:
    """The observations of one camera of a ground truth, its poses, and a
    growth state partway through: the first half of the camera's images
    posed, and the points those images place."""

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
        self.quats = np.ascontiguousarray(recon.quaternions_wxyz)
        self.tvec = np.ascontiguousarray(recon.translations)
        self.n_img = recon.image_count
        self.n_cl = recon.point_count
        images = np.flatnonzero(camera_of_image == 0)
        self.posed = np.zeros(self.n_img, bool)
        self.posed[images[: len(images) // 2]] = True
        self.unposed_images = images[len(images) // 2 :]
        # The ground truth's own points with every third finite one unplaced;
        # a point at infinity is a placed row, a direction, that the flags
        # mark.
        xyzw = np.asarray(recon.positions_xyzw)
        self.at_infinity = np.ascontiguousarray(recon.point_is_at_infinity)
        self.gt = np.ascontiguousarray(xyzw[:, :3])
        self.pts = self.gt.copy()
        self.pts[::3] = np.nan
        self.pts[self.at_infinity] = self.gt[self.at_infinity]

    def positions_only(self):
        """The points with the rows at infinity unplaced, which is how a
        caller with no flags keeps a direction out of a resection."""
        pts = self.pts.copy()
        pts[self.at_infinity] = np.nan
        return pts


@pytest.fixture(
    scope="module", params=[BULL_V02, KERRY_V02], ids=["pinhole", "fisheye"]
)
def scene(request):
    return _Scene(request.param)


def _bits(a):
    return np.ascontiguousarray(a).tobytes()


# ── count_observations_of_finite_points ────────────────────────────────────


def test_counts_equal_the_bincount_of_the_unposed_images(scene):
    pts = scene.positions_only()
    got = count_observations_of_finite_points(
        scene.obs_c, scene.obs_i, pts, scene.n_img, images=~scene.posed
    )
    want = _ref_counts(scene.obs_c, scene.obs_i, pts, scene.posed, scene.n_img)
    assert got.dtype == want.dtype == np.int64
    np.testing.assert_array_equal(got, want)
    # The comparison is of real counts: unposed images see placed points, and
    # no posed image is counted.
    assert got[scene.unposed_images].min() > 0
    assert not got[scene.posed].any()

    # Without `images` every image is counted.
    every = count_observations_of_finite_points(
        scene.obs_c, scene.obs_i, pts, scene.n_img
    )
    want = _ref_counts(
        scene.obs_c, scene.obs_i, pts, np.zeros(scene.n_img, bool), scene.n_img
    )
    np.testing.assert_array_equal(every, want)
    assert every[scene.posed].min() > 0


def test_counts_leave_out_the_points_at_infinity():
    # The bull ground truth has a point at infinity, and it is placed here.
    scene = _Scene(BULL_V02)
    scene.pts = scene.gt.copy()
    assert scene.at_infinity.sum() >= 1
    flagged = count_observations_of_finite_points(
        scene.obs_c,
        scene.obs_i,
        scene.pts,
        scene.n_img,
        point_at_infinity=scene.at_infinity,
    )
    by_row = count_observations_of_finite_points(
        scene.obs_c, scene.obs_i, scene.positions_only(), scene.n_img
    )
    unflagged = count_observations_of_finite_points(
        scene.obs_c, scene.obs_i, scene.pts, scene.n_img
    )
    np.testing.assert_array_equal(flagged, by_row)
    # Each observation of the point at infinity is one fewer in its image.
    seen = np.bincount(
        scene.obs_i[scene.at_infinity[scene.obs_c]], minlength=scene.n_img
    )
    assert seen.sum() >= 2
    np.testing.assert_array_equal(unflagged - flagged, seen)


def test_counts_refuse_bad_input(scene):
    pts = scene.pts
    with pytest.raises(ValueError, match="image_indexes has"):
        count_observations_of_finite_points(
            scene.obs_c, scene.obs_i[:-1], pts, scene.n_img
        )
    with pytest.raises(ValueError, match=r"points must have shape \(n, 3\)"):
        count_observations_of_finite_points(
            scene.obs_c, scene.obs_i, np.zeros((scene.n_cl, 4)), scene.n_img
        )
    with pytest.raises(ValueError, match="point_indexes.* and there are"):
        count_observations_of_finite_points(
            scene.obs_c, scene.obs_i, pts[:-1], scene.n_img
        )
    with pytest.raises(ValueError, match="image_indexes.* and there are"):
        count_observations_of_finite_points(
            scene.obs_c, scene.obs_i, pts, int(scene.obs_i.max())
        )
    with pytest.raises(ValueError, match="images has"):
        count_observations_of_finite_points(
            scene.obs_c, scene.obs_i, pts, scene.n_img, images=scene.posed[:-1]
        )
    with pytest.raises(ValueError, match="point_at_infinity has"):
        count_observations_of_finite_points(
            scene.obs_c,
            scene.obs_i,
            pts,
            scene.n_img,
            point_at_infinity=scene.at_infinity[:-1],
        )


def test_counts_refuse_an_image_count_past_the_cap(scene):
    # 2**27 images is the most counted. Each of these is refused before the
    # counts are allocated, so the test allocates nothing large.
    for image_count in (2**27 + 1, 2**40, 2**62):
        with pytest.raises(ValueError, match="image_count is .* at most 134217728"):
            count_observations_of_finite_points(
                scene.obs_c, scene.obs_i, scene.pts, image_count
            )


def test_an_infinite_row_is_unplaced():
    # Point 0 is a position, and points 1, 2 and 3 are unplaced: their first
    # coordinates are NaN, +inf and -inf.
    pts = np.array(
        [[0.0, 0.0, 5.0], [np.nan, 0.0, 5.0], [np.inf, 0.0, 5.0], [-np.inf, 0.0, 5.0]]
    )
    obs_c = np.array([0, 1, 2, 3], dtype=np.uint32)
    obs_i = np.zeros(4, dtype=np.uint32)
    uv = np.arange(8, dtype=np.float64).reshape(4, 2)
    assert count_observations_of_finite_points(obs_c, obs_i, pts, 1).tolist() == [1]
    got = gather_image_correspondences(0, obs_c, obs_i, uv, pts)
    assert got["observation_indexes"].tolist() == [0]


# ── gather_image_correspondences ───────────────────────────────────────────


def test_gather_equals_the_masked_rows(scene):
    pts = scene.positions_only()
    counts = count_observations_of_finite_points(
        scene.obs_c, scene.obs_i, pts, scene.n_img
    )
    for image in scene.unposed_images[:4]:
        got = gather_image_correspondences(
            int(image), scene.obs_c, scene.obs_i, scene.u, pts
        )
        rows, uv, world = _ref_gather(scene.obs_c, scene.obs_i, scene.u, pts, image)
        assert set(got) == {"observation_indexes", "uv", "points"}
        assert got["observation_indexes"].dtype == rows.dtype == np.int64
        np.testing.assert_array_equal(got["observation_indexes"], rows)
        assert _bits(got["uv"]) == _bits(uv)
        assert _bits(got["points"]) == _bits(world)
        assert got["uv"].shape == (len(rows), 2)
        assert got["points"].shape == (len(rows), 3)
        assert len(rows) == counts[image] > 0
        # With the flags, the same rows from the points as they are.
        flagged = gather_image_correspondences(
            int(image),
            scene.obs_c,
            scene.obs_i,
            scene.u,
            scene.pts,
            point_at_infinity=scene.at_infinity,
        )
        np.testing.assert_array_equal(flagged["observation_indexes"], rows)
        assert _bits(flagged["points"]) == _bits(world)


def test_gather_of_an_image_with_no_rows_is_empty(scene):
    got = gather_image_correspondences(
        scene.n_img + 5, scene.obs_c, scene.obs_i, scene.u, scene.pts
    )
    assert got["observation_indexes"].shape == (0,)
    assert got["uv"].shape == (0, 2)
    assert got["points"].shape == (0, 3)


def test_gather_refuses_bad_input(scene):
    with pytest.raises(ValueError, match="uv has"):
        gather_image_correspondences(
            0, scene.obs_c, scene.obs_i, scene.u[:-1], scene.pts
        )
    with pytest.raises(ValueError, match="image_indexes has"):
        gather_image_correspondences(
            0, scene.obs_c, scene.obs_i[:-1], scene.u, scene.pts
        )
    with pytest.raises(ValueError, match=r"uv must have shape \(n, 2\)"):
        gather_image_correspondences(
            0, scene.obs_c, scene.obs_i, np.zeros((len(scene.obs_c), 3)), scene.pts
        )
    with pytest.raises(ValueError, match="point_indexes.* and there are"):
        gather_image_correspondences(
            0, scene.obs_c, scene.obs_i, scene.u, scene.pts[:-1]
        )
    with pytest.raises(ValueError, match="point_at_infinity has"):
        gather_image_correspondences(
            0,
            scene.obs_c,
            scene.obs_i,
            scene.u,
            scene.pts,
            point_at_infinity=scene.at_infinity[:-1],
        )


# ── pose_inlier_fraction ───────────────────────────────────────────────────


def test_inlier_fraction_equals_the_residual_kernel_then_the_count(scene):
    pts = scene.positions_only()
    seen = []
    for image in scene.unposed_images[:4]:
        g = gather_image_correspondences(
            int(image), scene.obs_c, scene.obs_i, scene.u, pts
        )
        # The pose a resection of the image finds: the stored pose belongs to
        # the image's own intrinsics, which the shared camera leaves out.
        found = resect_pose(scene.cam, g["uv"], g["points"])
        q, t = found["quaternion_wxyz"], found["translation"]
        for threshold in (0.5, 3.0):
            got = pose_inlier_fraction(scene.cam, q, t, g["uv"], g["points"], threshold)
            want = _ref_inlier_fraction(
                scene.cam, q, t, g["points"], g["uv"], threshold
            )
            assert got == want
            seen.append(got)
        # At 3 px it is the score the resection returned.
        assert got == found["inlier_fraction"]
        # Under another image's pose the same correspondences fit worse.
        other = int(scene.unposed_images[-1])
        q, t = scene.quats[other], scene.tvec[other]
        wrong = pose_inlier_fraction(scene.cam, q, t, g["uv"], g["points"], 3.0)
        assert wrong == _ref_inlier_fraction(scene.cam, q, t, g["points"], g["uv"])
        assert wrong < got
    # The fractions compared are not all 0 or all 1.
    assert 0.0 < min(seen) < max(seen) <= 1.0


def test_inlier_fraction_counts_unplaced_points_and_is_zero_for_none(scene):
    image = int(scene.unposed_images[0])
    g = gather_image_correspondences(
        image, scene.obs_c, scene.obs_i, scene.u, scene.positions_only()
    )
    found = resect_pose(scene.cam, g["uv"], g["points"])
    q, t = found["quaternion_wxyz"], found["translation"]
    whole = pose_inlier_fraction(scene.cam, q, t, g["uv"], g["points"], 3.0)
    n = len(g["uv"])
    inliers = round(whole * n)
    assert inliers > 0
    # An unplaced row is counted and is not an inlier.
    uv = np.vstack([g["uv"], [[10.0, 10.0]]])
    world = np.vstack([g["points"], [[np.nan, np.nan, np.nan]]])
    assert pose_inlier_fraction(scene.cam, q, t, uv, world, 3.0) == inliers / (n + 1)
    assert (
        pose_inlier_fraction(scene.cam, q, t, np.zeros((0, 2)), np.zeros((0, 3)), 3.0)
        == 0.0
    )


def test_inlier_fraction_refuses_bad_input(scene):
    q, t = scene.quats[0], scene.tvec[0]
    with pytest.raises(ValueError, match="points has 1 entries but uv has 2"):
        pose_inlier_fraction(scene.cam, q, t, np.zeros((2, 2)), np.zeros((1, 3)), 3.0)
    with pytest.raises(ValueError, match=r"uv must have shape \(n, 2\)"):
        pose_inlier_fraction(scene.cam, q, t, np.zeros((2, 3)), np.zeros((2, 3)), 3.0)
    with pytest.raises(ValueError, match=r"points must have shape \(n, 3\)"):
        pose_inlier_fraction(scene.cam, q, t, np.zeros((2, 2)), np.zeros((2, 2)), 3.0)


# ── triangulate_unplaced_points ────────────────────────────────────────────


def test_triangulation_equals_the_masked_triangulate_points(scene):
    for start in (np.full((scene.n_cl, 3), np.nan), scene.positions_only()):
        out = triangulate_unplaced_points(
            scene.cam,
            scene.obs_c,
            scene.obs_i,
            scene.u,
            scene.quats,
            scene.tvec,
            scene.posed,
            start,
        )
        want = _ref_triangulate_fill(
            scene.obs_c,
            scene.obs_i,
            scene.u,
            scene.quats,
            scene.tvec,
            scene.posed,
            scene.n_cl,
            scene.cam,
            start.copy(),
        )
        assert set(out) == {"points", "point_at_infinity", "placed"}
        assert _bits(out["points"]) == _bits(want)
        assert out["point_at_infinity"] is None
        # It placed points, left some unplaced, and changed no placed row.
        was_placed = ~np.isnan(start[:, 0])
        now_placed = ~np.isnan(out["points"][:, 0])
        assert out["placed"] == int((now_placed & ~was_placed).sum()) > 0
        assert not now_placed.all()
        assert _bits(out["points"][was_placed]) == _bits(start[was_placed])
        # The input array is not written.
        assert np.isnan(start[~was_placed]).all()


def test_triangulation_counts_only_the_rows_that_end_placed(scene):
    start = np.full((scene.n_cl, 3), np.nan)
    args = (scene.cam, scene.obs_c, scene.obs_i, scene.u, scene.quats)
    whole = triangulate_unplaced_points(*args, scene.tvec, scene.posed, start)
    # One posed image's translation is not finite, so the solve of every
    # point that image observes gives no finite point.
    image = int(np.flatnonzero(scene.posed)[0])
    tvec = scene.tvec.copy()
    tvec[image] = np.nan
    out = triangulate_unplaced_points(*args, tvec, scene.posed, start)
    now_placed = np.isfinite(out["points"][:, 0])
    assert out["placed"] == int(now_placed.sum())
    assert 0 < out["placed"] < whole["placed"]
    # The points the image does not observe are placed as before.
    seen = np.zeros(scene.n_cl, bool)
    seen[scene.obs_c[scene.obs_i == image]] = True
    assert _bits(out["points"][~seen]) == _bits(whole["points"][~seen])
    assert not now_placed[seen].any()


def test_triangulation_keeps_directions_and_clears_the_flags_it_fills(scene):
    start = scene.pts.copy()
    flags = scene.at_infinity.copy()
    # Two unplaced rows carry a stale flag; one of them is placed below.
    directions = start[flags].copy()
    unplaced = np.flatnonzero(np.isnan(start[:, 0]))
    plain = triangulate_unplaced_points(
        scene.cam,
        scene.obs_c,
        scene.obs_i,
        scene.u,
        scene.quats,
        scene.tvec,
        scene.posed,
        start,
    )
    filled = unplaced[~np.isnan(plain["points"][unplaced, 0])]
    left = unplaced[np.isnan(plain["points"][unplaced, 0])]
    assert len(filled) and len(left)
    flags[filled[0]] = True
    flags[left[0]] = True
    out = triangulate_unplaced_points(
        scene.cam,
        scene.obs_c,
        scene.obs_i,
        scene.u,
        scene.quats,
        scene.tvec,
        scene.posed,
        start,
        point_at_infinity=flags,
    )
    assert _bits(out["points"]) == _bits(plain["points"])
    want = flags.copy()
    want[filled[0]] = False
    np.testing.assert_array_equal(out["point_at_infinity"], want)
    assert out["point_at_infinity"][left[0]] and flags[filled[0]]
    # The rows that are directions are as they were.
    assert _bits(out["points"][scene.at_infinity]) == _bits(directions)


def test_triangulation_does_not_read_an_unposed_images_pose(scene):
    quats = scene.quats.copy()
    quats[~scene.posed] = 0.0
    start = np.full((scene.n_cl, 3), np.nan)
    args = (scene.cam, scene.obs_c, scene.obs_i, scene.u)
    a = triangulate_unplaced_points(*args, scene.quats, scene.tvec, scene.posed, start)
    b = triangulate_unplaced_points(*args, quats, scene.tvec, scene.posed, start)
    assert _bits(a["points"]) == _bits(b["points"])
    # A posed image's quaternion is used as given, so one that is not unit is
    # refused.
    posed_image = int(np.flatnonzero(scene.posed)[0])
    quats[posed_image] = 2.0 * scene.quats[posed_image]
    with pytest.raises(ValueError, match="which is not a rotation"):
        triangulate_unplaced_points(*args, quats, scene.tvec, scene.posed, start)


def test_triangulation_refuses_bad_input(scene):
    start = np.full((scene.n_cl, 3), np.nan)
    cam, c, i, u = scene.cam, scene.obs_c, scene.obs_i, scene.u
    q, t, posed = scene.quats, scene.tvec, scene.posed
    with pytest.raises(ValueError, match="image_indexes has"):
        triangulate_unplaced_points(cam, c, i[:-1], u, q, t, posed, start)
    with pytest.raises(ValueError, match="uv has"):
        triangulate_unplaced_points(cam, c, i, u[:-1], q, t, posed, start)
    with pytest.raises(ValueError, match="translations has"):
        triangulate_unplaced_points(cam, c, i, u, q, t[:-1], posed, start)
    with pytest.raises(ValueError, match="posed has"):
        triangulate_unplaced_points(cam, c, i, u, q, t, posed[:-1], start)
    with pytest.raises(ValueError, match="point_indexes.* and there are"):
        triangulate_unplaced_points(cam, c, i, u, q, t, posed, start[:-1])
    with pytest.raises(ValueError, match="image_indexes.* and there are"):
        n = int(i.max())
        triangulate_unplaced_points(cam, c, i, u, q[:n], t[:n], posed[:n], start)
    with pytest.raises(ValueError, match="point_indexes must be nondecreasing"):
        triangulate_unplaced_points(cam, c[::-1].copy(), i, u, q, t, posed, start)
    with pytest.raises(ValueError, match="point_at_infinity has"):
        triangulate_unplaced_points(
            cam, c, i, u, q, t, posed, start, point_at_infinity=np.zeros(3, bool)
        )
    with pytest.raises(ValueError, match=r"quaternions_wxyz must have shape \(n, 4\)"):
        triangulate_unplaced_points(cam, c, i, u, q[:, :3], t, posed, start)


# ── The steps together: a growth loop ──────────────────────────────────────


def _grow(scene, numpy_steps):
    """Register the scene's unposed images one at a time from the posed half
    and its triangulated points, choosing each by the count, as a Python
    growth loop does; with the NumPy steps or with the bindings."""
    obs_c, obs_i, u, cam = scene.obs_c, scene.obs_i, scene.u, scene.cam
    n_img, n_cl = scene.n_img, scene.n_cl
    quats, tvec, posed = scene.quats.copy(), scene.tvec.copy(), scene.posed.copy()
    quats[~posed] = [1.0, 0.0, 0.0, 0.0]
    pts = np.full((n_cl, 3), np.nan)

    def fill(pts):
        if numpy_steps:
            return _ref_triangulate_fill(
                obs_c, obs_i, u, quats, tvec, posed, n_cl, cam, pts
            )
        return triangulate_unplaced_points(
            cam, obs_c, obs_i, u, quats, tvec, posed, pts
        )["points"]

    pts = fill(pts)
    order, fractions, blocked = [], [], set()
    while True:
        if numpy_steps:
            cnt = _ref_counts(obs_c, obs_i, pts, posed, n_img)
        else:
            cnt = count_observations_of_finite_points(
                obs_c, obs_i, pts, n_img, images=~posed
            )
        for j in blocked:
            cnt[j] = 0
        i = int(np.argmax(cnt))
        if cnt[i] < 6:
            break
        if numpy_steps:
            _, uv, world = _ref_gather(obs_c, obs_i, u, pts, i)
        else:
            g = gather_image_correspondences(i, obs_c, obs_i, u, pts)
            uv, world = g["uv"], g["points"]
        found = resect_pose(cam, np.ascontiguousarray(uv), np.ascontiguousarray(world))
        if found is None:
            blocked.add(i)
            continue
        quats[i], tvec[i], posed[i] = (
            found["quaternion_wxyz"],
            found["translation"],
            True,
        )
        order.append(i)
        pts = fill(pts)
        if numpy_steps:
            _, uv, world = _ref_gather(obs_c, obs_i, u, pts, i)
            fractions.append(_ref_inlier_fraction(cam, quats[i], tvec[i], world, uv))
        else:
            g = gather_image_correspondences(i, obs_c, obs_i, u, pts)
            fractions.append(
                pose_inlier_fraction(cam, quats[i], tvec[i], g["uv"], g["points"], 3.0)
            )
    return order, fractions, quats, tvec, pts, posed


def test_a_growth_loop_on_the_bindings_equals_the_one_on_numpy(scene):
    by_numpy = _grow(scene, numpy_steps=True)
    by_binding = _grow(scene, numpy_steps=False)
    order, fractions, quats, tvec, pts, posed = by_binding
    assert order == by_numpy[0]
    assert fractions == by_numpy[1]
    for got, want in zip(by_binding[2:], by_numpy[2:]):
        assert _bits(got) == _bits(want)
    # The loop registered every image it started without, each fitting more
    # than half of its correspondences within 3 px.
    assert sorted(order) == sorted(int(i) for i in scene.unposed_images)
    assert posed[scene.unposed_images].all()
    assert min(fractions) > 0.5
