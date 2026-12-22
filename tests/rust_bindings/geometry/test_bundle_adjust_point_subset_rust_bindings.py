# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The adjustment step of a growth loop
(``sfmtool.geometry.bundle_adjust_point_subset``; see
``specs/core/geometry/point-subset-adjustment.md``).

Under an explicit schedule the binding is compared, bit for bit, with the
three calls it replaces in a solver written in Python: the point subset of the
placed observations (``select_point_subset_of_tracks``), the bundle adjustment
of those rows (``bundle_adjust`` with one camera), and the count of residuals
under the inlier bound over a denominator selected once per posed set. The
reference functions below are those lines, with a pose held as a quaternion
where the solver they come from holds a rotation vector, and with the rank
given per point where that solver scatters a per-observation rank into one.
By default it is compared with the same selection followed by
``bundle_adjust_in_passes``, the points out of the solve unplaced and the
inliers counted within five noise levels (``median_noise``).

The reference reads a row as unplaced with ``np.isnan``, and the binding reads
it as unplaced when its first coordinate is not finite. The two agree here
because the points of these scenes hold no infinite value.

Both sides run the same kernel in the same process, on the same rayon pool, so
they are compared for equal bits rather than within a tolerance.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    Inclusion,
    bundle_adjust,
    bundle_adjust_in_passes,
    bundle_adjust_point_subset,
    median_noise,
)
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction, select_point_subset_of_tracks
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
KERRY_V02 = KERRY_PARK_DIR / "kerry_park_ground_truth_v02.sfmr"

DEFAULT_SCHEDULE = ((50.0, 5.0), (12.0, 2.0), (4.0, 1.0))
SHORT_SCHEDULE = ((12.0, 2.0), (4.0, 1.0))


# ── The lines of the Python solver ─────────────────────────────────────────


def _ref_ba_selection(
    posed, obs_c, obs_i, rank_c, n_cl, caps, rows=None, min_track_length=2
):
    """Per-observation mask of a bundle adjustment's rows: the point subset
    over the posed images, under the two caps, in rank order. ``rows``
    restricts the candidates. With ``min_track_length=1`` and no ``rows`` it
    is the inlier denominator of a posed set."""
    max_cl, obs_per_img = caps
    idx = np.arange(len(obs_c)) if rows is None else np.flatnonzero(rows)
    sel = select_point_subset_of_tracks(
        obs_c[idx].astype(np.uint32),
        obs_i[idx].astype(np.uint32),
        n_cl,
        len(posed),
        max_points=max_cl,
        max_observations_per_image=obs_per_img,
        min_observations_per_image=0,
        min_track_length=min_track_length,
        order="rank",
        rank=rank_c,
        images=np.asarray(posed, dtype=bool),
    )
    keep = np.zeros(len(obs_c), dtype=bool)
    keep[idx[sel["keep_observation"]]] = True
    return keep


def _ref_bundle_adjust(
    cam,
    obs_c,
    obs_i,
    u,
    quats,
    tvec,
    pts,
    opt_f,
    schedule=DEFAULT_SCHEDULE,
    max_nfev=60,
    **kwargs,
):
    """The kernel with every image taken through ``cam``, the crossing off."""
    return bundle_adjust(
        [cam],
        np.zeros(len(quats), dtype=np.uint32),
        np.ascontiguousarray(quats),
        np.ascontiguousarray(tvec, dtype=np.float64),
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(u, dtype=np.float64),
        obs_i.astype(np.uint32),
        obs_c.astype(np.uint32),
        free_points_cross=False,
        opt_f=opt_f,
        schedule=[(float(t), float(s)) for t, s in schedule],
        max_iters=max_nfev,
        **kwargs,
    )


def _ref_inlier_fraction(res, denom):
    return float((res < 2.0).sum() / max(int(denom.sum()), 1))


# ── Data ───────────────────────────────────────────────────────────────────


class _Scene:
    """The observations of one camera of a ground truth, its poses moved a
    little, two thirds of its images posed, and the points with every third
    row unplaced. A point at infinity is unplaced too in ``pts`` and is a
    direction in ``pts_with_directions``."""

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
        rng = np.random.default_rng(3)
        self.quats = np.ascontiguousarray(recon.quaternions_wxyz)
        self.tvec = np.ascontiguousarray(recon.translations) + 1e-3 * (
            rng.standard_normal((self.n_img, 3))
        )
        images = np.flatnonzero(camera_of_image == 0)
        self.posed = np.zeros(self.n_img, bool)
        self.posed[images[: 2 * len(images) // 3]] = True
        xyzw = np.asarray(recon.positions_xyzw)
        self.at_infinity = np.ascontiguousarray(recon.point_is_at_infinity)
        self.pts_with_directions = np.ascontiguousarray(xyzw[:, :3]).copy()
        self.pts_with_directions[::3] = np.nan
        self.at_infinity_placed = self.at_infinity & ~np.isnan(
            self.pts_with_directions[:, 0]
        )
        self.pts = self.pts_with_directions.copy()
        self.pts[self.at_infinity] = np.nan
        # Longest tracks first, ties by point index.
        self.rank = -np.bincount(self.obs_c, minlength=self.n_cl).astype(np.float64)


@pytest.fixture(
    scope="module", params=[BULL_V02, KERRY_V02], ids=["pinhole", "fisheye"]
)
def scene(request):
    return _Scene(request.param)


# The caps of the solver the reference lines come from, which do not bind on
# these scenes, and a pair that binds.
CAPS = [(3000, 250), (120, 40)]


def _call(sc, caps, pts=None, **kwargs):
    """The binding with the reference's selection settings."""
    kwargs.setdefault("free_points_cross", False)
    if "schedule" in kwargs:
        kwargs.setdefault("inlier_px", 2.0)
    return bundle_adjust_point_subset(
        sc.cam,
        sc.obs_c,
        sc.obs_i,
        sc.u,
        sc.quats,
        sc.tvec,
        sc.pts if pts is None else pts,
        max_points=caps[0],
        max_observations_per_image=caps[1],
        min_observations_per_image=0,
        min_track_length=2,
        order="rank",
        rank=sc.rank,
        images=sc.posed,
        **kwargs,
    )


def _assert_same(sc, out, ref, live, denom):
    """``out`` is the reference adjustment ``ref`` of the rows ``live``,
    scored over ``denom``."""
    for key in ("quaternions_wxyz", "translations", "points"):
        assert np.asarray(out[key]).tobytes() == np.asarray(ref[key]).tobytes(), key
    np.testing.assert_array_equal(out["observation_in_adjustment"], live)
    res = np.asarray(ref["residual_norms"])
    got = np.asarray(out["residual_norms"])
    assert got[live].tobytes() == res.tobytes()
    assert np.all(np.isposinf(got[~live]))
    assert out["camera"].to_dict() == ref["cameras"][0].to_dict()
    assert out["inlier_denominator"] == int(denom.sum())
    assert out["inlier_count"] == int((res < 2.0).sum())
    assert out["inlier_fraction"] == _ref_inlier_fraction(res, denom)
    # The comparison is of an adjustment that did something.
    assert not np.array_equal(
        np.asarray(out["translations"])[sc.posed], sc.tvec[sc.posed]
    )
    assert 0.5 < out["inlier_fraction"] <= 1.0


# ── The binding against the solver's lines ─────────────────────────────────


@pytest.mark.parametrize("caps", CAPS, ids=["solver-caps", "binding-caps"])
@pytest.mark.parametrize(
    "opt_f, schedule, max_nfev",
    [
        # The probe: fixed focal, the two-round schedule.
        (False, SHORT_SCHEDULE, 30),
        # A scan candidate: fixed focal, the default schedule.
        (False, DEFAULT_SCHEDULE, 25),
        # A release round: free focal.
        (True, DEFAULT_SCHEDULE, 30),
    ],
    ids=["fixed-probe", "fixed-scan", "free-focal"],
)
def test_matches_selection_adjustment_and_score(scene, caps, opt_f, schedule, max_nfev):
    sc = scene
    live = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        ~np.isnan(sc.pts[sc.obs_c, 0]),
    )
    ref = _ref_bundle_adjust(
        sc.cam,
        sc.obs_c[live],
        sc.obs_i[live],
        sc.u[live],
        sc.quats,
        sc.tvec,
        sc.pts,
        opt_f,
        schedule=schedule,
        max_nfev=max_nfev,
        min_track=2,
        min_obs=12,
    )
    denom = _ref_ba_selection(
        sc.posed, sc.obs_c, sc.obs_i, sc.rank, sc.n_cl, caps, min_track_length=1
    )
    out = _call(
        sc,
        caps,
        opt_f=opt_f,
        schedule=list(schedule),
        max_iters=max_nfev,
        min_track=2,
        min_obs=12,
    )
    _assert_same(sc, out, ref, live, denom)

    placed = sc.posed[sc.obs_i] & ~np.isnan(sc.pts[sc.obs_c, 0])
    if caps == CAPS[1]:
        # The caps bind: the adjustment is given fewer rows than are placed
        # in the posed images, and no image more than its cap.
        assert live.sum() < placed.sum()
        assert np.bincount(sc.obs_i[live]).max() == caps[1]
    # The denominator counts rows of unplaced points, so it is the larger.
    assert int(denom.sum()) > int(live.sum())
    focal = out["camera"].to_dict()["parameters"]["focal_length"]
    start = sc.cam.to_dict()["parameters"]["focal_length"]
    assert (focal != start) == opt_f


def test_matches_with_the_spline_released(scene):
    # The lens arm: the focal and the spline released together, on the rows
    # one selection chose, with the kernel's own minimum track and floor.
    sc, caps = scene, CAPS[0]
    live = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        ~np.isnan(sc.pts[sc.obs_c, 0]),
    )
    ref = _ref_bundle_adjust(
        sc.cam,
        sc.obs_c[live],
        sc.obs_i[live],
        sc.u[live],
        sc.quats,
        sc.tvec,
        sc.pts,
        True,
        schedule=SHORT_SCHEDULE,
        max_nfev=30,
        opt_bspline=True,
    )
    denom = _ref_ba_selection(
        sc.posed, sc.obs_c, sc.obs_i, sc.rank, sc.n_cl, caps, min_track_length=1
    )
    out = _call(
        sc,
        caps,
        opt_f=True,
        opt_distortion=True,
        schedule=list(SHORT_SCHEDULE),
        max_iters=30,
    )
    _assert_same(sc, out, ref, live, denom)
    assert out["camera"].to_dict() != sc.cam.to_dict()


def test_matches_on_restricted_rows(scene):
    # A caller's own restriction of the candidates, beside the placed rows:
    # every fourth observation is left out of the adjustment and of the
    # denominator.
    sc, caps = scene, CAPS[1]
    candidates = np.arange(len(sc.obs_c)) % 4 != 0
    live = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        candidates & ~np.isnan(sc.pts[sc.obs_c, 0]),
    )
    ref = _ref_bundle_adjust(
        sc.cam,
        sc.obs_c[live],
        sc.obs_i[live],
        sc.u[live],
        sc.quats,
        sc.tvec,
        sc.pts,
        False,
        min_track=2,
        min_obs=12,
    )
    denom = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        candidates,
        min_track_length=1,
    )
    out = _call(sc, caps, candidates=candidates, schedule=list(DEFAULT_SCHEDULE))
    _assert_same(sc, out, ref, live, denom)
    assert not np.any(np.asarray(out["observation_in_adjustment"])[~candidates])
    unrestricted = _call(sc, caps)
    assert out["inlier_denominator"] < unrestricted["inlier_denominator"]


def test_matches_with_points_at_infinity(scene):
    # Directions handed in with their flags, the crossing off: each keeps its
    # representation, and the flags come back for the placed rows.
    sc, caps = scene, CAPS[0]
    pts = sc.pts_with_directions
    live = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        ~np.isnan(pts[sc.obs_c, 0]),
    )
    ref = _ref_bundle_adjust(
        sc.cam,
        sc.obs_c[live],
        sc.obs_i[live],
        sc.u[live],
        sc.quats,
        sc.tvec,
        pts,
        False,
        min_track=2,
        min_obs=12,
        point_at_infinity=sc.at_infinity,
    )
    denom = _ref_ba_selection(
        sc.posed, sc.obs_c, sc.obs_i, sc.rank, sc.n_cl, caps, min_track_length=1
    )
    out = _call(
        sc,
        caps,
        pts=pts,
        point_at_infinity=sc.at_infinity,
        schedule=list(DEFAULT_SCHEDULE),
    )
    _assert_same(sc, out, ref, live, denom)
    flags = np.asarray(out["point_at_infinity"])
    points = np.asarray(out["points"])
    np.testing.assert_array_equal(flags, sc.at_infinity & ~np.isnan(points[:, 0]))
    if sc.at_infinity_placed.any():
        assert flags.any()
        np.testing.assert_allclose(np.linalg.norm(points[flags], axis=1), 1.0)


def _ref_passes(sc, live, pts, opt_f=False, point_at_infinity=None):
    """The adjustment in passes over the rows ``live``, with every point they
    do not name excluded; every point out of the solve at the end unplaced;
    and the inliers within five noise levels, the passes' inlier test, at the
    noise level the adjusted state measures."""
    obs_c = sc.obs_c[live].astype(np.uint32)
    obs_i = sc.obs_i[live].astype(np.uint32)
    named = np.zeros(sc.n_cl, dtype=bool)
    named[obs_c] = True
    inclusion = Inclusion(
        np.zeros(len(obs_c), dtype=np.uint8),
        np.where(named, 0, 2).astype(np.uint8),
        np.zeros(sc.n_img, dtype=np.uint8),
    )
    run = bundle_adjust_in_passes(
        [sc.cam],
        np.zeros(sc.n_img, dtype=np.uint32),
        np.ascontiguousarray(sc.quats),
        np.ascontiguousarray(sc.tvec, dtype=np.float64),
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(sc.u[live], dtype=np.float64),
        obs_i,
        obs_c,
        inclusion=inclusion,
        point_at_infinity=point_at_infinity,
        free_points_cross=False,
        opt_f=opt_f,
    )
    solve = run["solve"]
    in_solve_points = np.asarray(run["inclusion"].points) == 0
    points = np.asarray(solve["points"]).copy()
    points[~in_solve_points] = np.nan
    res = np.asarray(solve["residual_norms"]).copy()
    res[np.isnan(res)] = np.inf
    res[~in_solve_points[obs_c]] = np.inf
    resolution = max(sc.cam.width, sc.cam.height) * float(np.finfo(np.float32).eps)
    sigma = median_noise(res, obs_i, obs_c, run["inclusion"], resolution).sigma_px
    in_solve = (np.asarray(run["inclusion"].observations) == 0) & in_solve_points[obs_c]
    return {
        "run": run,
        "points": points,
        "res": res,
        "sigma": sigma,
        "inliers": int(((res < 5.0 * sigma) & in_solve).sum()),
        "in_solve": in_solve,
    }


@pytest.mark.parametrize("caps", CAPS, ids=["solver-caps", "binding-caps"])
@pytest.mark.parametrize("opt_f", [False, True], ids=["fixed", "free-focal"])
def test_by_default_matches_selection_passes_and_score(scene, caps, opt_f):
    # The default: the adjustment in passes over the selected rows, the
    # points out of the solve unplaced, and the inliers in units of the noise
    # level the adjusted state measures.
    sc = scene
    live = _ref_ba_selection(
        sc.posed,
        sc.obs_c,
        sc.obs_i,
        sc.rank,
        sc.n_cl,
        caps,
        ~np.isnan(sc.pts[sc.obs_c, 0]),
    )
    ref = _ref_passes(sc, live, sc.pts, opt_f=opt_f)
    denom = _ref_ba_selection(
        sc.posed, sc.obs_c, sc.obs_i, sc.rank, sc.n_cl, caps, min_track_length=1
    )
    out = _call(sc, caps, opt_f=opt_f)
    solve = ref["run"]["solve"]
    for key in ("quaternions_wxyz", "translations"):
        assert np.asarray(out[key]).tobytes() == np.asarray(solve[key]).tobytes(), key
    assert np.asarray(out["points"]).tobytes() == ref["points"].tobytes()
    np.testing.assert_array_equal(out["observation_in_adjustment"], live)
    got = np.asarray(out["residual_norms"])
    assert got[live].tobytes() == ref["res"].tobytes()
    assert np.all(np.isposinf(got[~live]))
    assert out["camera"].to_dict() == solve["cameras"][0].to_dict()
    passes = out["passes"]
    assert passes["sigma_px"] == ref["sigma"]
    assert passes["end"] == ref["run"]["end"] == "settled"
    assert len(passes["passes"]) == len(ref["run"]["passes"])
    assert out["inlier_bound_px"] == 5.0 * ref["sigma"]
    assert out["inlier_count"] == ref["inliers"]
    assert out["inlier_denominator"] == int(denom.sum())
    assert out["inlier_fraction"] == ref["inliers"] / int(denom.sum())
    # The lists are in this call's rows and points.
    rows = np.flatnonzero(live)
    set_aside = rows[np.asarray(ref["run"]["inclusion"].observations) == 1]
    np.testing.assert_array_equal(passes["set_aside"], set_aside)
    start, ref_start = passes["consensus_start"], ref["run"]["consensus_start"]
    assert start["sigma_px"] == ref_start["sigma_px"]
    np.testing.assert_array_equal(start["set_aside"], rows[ref_start["set_aside"]])
    np.testing.assert_array_equal(
        passes["points_set_aside"],
        np.flatnonzero(np.asarray(ref["run"]["inclusion"].points) == 1),
    )
    # The adjustment did something, and the bound is the noise level's, a
    # fraction of a pixel on these captures.
    assert not np.array_equal(
        np.asarray(out["translations"])[sc.posed], sc.tvec[sc.posed]
    )
    assert 0.05 < ref["sigma"] < 0.3
    assert 0.5 < out["inlier_fraction"] <= 1.0
    focal = out["camera"].to_dict()["parameters"]["focal_length"]
    start = sc.cam.to_dict()["parameters"]["focal_length"]
    assert (focal != start) == opt_f


def test_by_default_the_points_out_of_the_solve_come_back_unplaced(scene):
    # A point the selection does not name, and a point the passes set aside,
    # comes back unplaced, and its observations are no inliers; an
    # observation set aside keeps its residual norm and is no inlier.
    sc, caps = scene, CAPS[1]
    out = _call(sc, caps)
    passes = out["passes"]
    given = np.asarray(out["observation_in_adjustment"])
    named = np.zeros(sc.n_cl, dtype=bool)
    named[sc.obs_c[given]] = True
    points = np.asarray(out["points"])
    in_solve = named.copy()
    in_solve[passes["points_set_aside"]] = False
    np.testing.assert_array_equal(~np.isnan(points[:, 0]), in_solve)
    # The caps leave placed points out, so the comparison is not empty.
    assert (~named & ~np.isnan(sc.pts[:, 0])).any()
    res = np.asarray(out["residual_norms"])
    counted = given.copy()
    counted[passes["set_aside"]] = False
    set_aside = passes["set_aside"]
    # One whose point is still in the solve keeps its residual norm.
    of_points_in_solve = set_aside[in_solve[sc.obs_c[set_aside]]]
    assert len(of_points_in_solve) > 0
    assert np.isfinite(res[of_points_in_solve]).all()
    assert np.isposinf(res[set_aside[~in_solve[sc.obs_c[set_aside]]]]).all()
    assert out["inlier_count"] == int((counted & (res < out["inlier_bound_px"])).sum())
    # An image the adjustment is given no observation of is unconstrained.
    assert set(np.flatnonzero(~sc.posed)) <= set(passes["unconstrained"].tolist())


# ── The binding's own contract ─────────────────────────────────────────────


def test_returns_new_arrays_and_changes_no_argument(scene):
    sc = scene
    before = [a.copy() for a in (sc.quats, sc.tvec, sc.pts, sc.at_infinity)]
    out = _call(sc, CAPS[0], point_at_infinity=sc.at_infinity)
    for a, b in zip((sc.quats, sc.tvec, sc.pts, sc.at_infinity), before):
        assert a.tobytes() == b.tobytes()
    assert np.asarray(out["quaternions_wxyz"]).shape == (sc.n_img, 4)
    assert np.asarray(out["translations"]).shape == (sc.n_img, 3)
    assert np.asarray(out["points"]).shape == (sc.n_cl, 3)
    assert np.asarray(out["point_at_infinity"]).shape == (sc.n_cl,)
    assert np.asarray(out["residual_norms"]).shape == (len(sc.obs_c),)
    assert out["free_point_decision"] is None
    crossed = _call(sc, CAPS[0], free_points_cross=True)
    assert crossed["free_point_decision"]["decided"] is True


def test_reports_through_a_progress_and_gives_the_same_result(scene):
    sc = scene
    plain = _call(sc, CAPS[1])
    events = []
    out = _call(sc, CAPS[1], progress=Progress(on_event=events.append))
    for key in ("quaternions_wxyz", "translations", "points", "residual_norms"):
        assert np.asarray(out[key]).tobytes() == np.asarray(plain[key]).tobytes(), key
    top = [e.phase for e in events if isinstance(e, Event.Enter) and e.depth == 0]
    assert top == [
        "Select reference observations",
        "Select observations",
        "Adjust poses and points",
    ]


def test_stops_when_its_progress_is_cancelled(scene):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        _call(scene, CAPS[0], progress=progress)


def test_refused_input_raises_value_error(scene):
    sc, caps = scene, CAPS[0]
    with pytest.raises(ValueError, match="schedule"):
        _call(sc, caps, schedule=[])
    with pytest.raises(ValueError, match="inlier bound"):
        _call(sc, caps, schedule=list(DEFAULT_SCHEDULE), inlier_px=0.0)
    # The schedule's settings without one, the passes' with one, and a
    # setting of the passes out of its range or not theirs.
    with pytest.raises(ValueError, match="inlier_px is the schedule's"):
        _call(sc, caps, inlier_px=2.0)
    with pytest.raises(ValueError, match="min_track is the schedule's"):
        _call(sc, caps, min_track=2)
    with pytest.raises(ValueError, match="give one or the other"):
        _call(sc, caps, schedule=list(DEFAULT_SCHEDULE), passes={"max_passes": 3})
    with pytest.raises(ValueError, match="max_passes"):
        _call(sc, caps, passes={"max_passes": 0})
    with pytest.raises(ValueError, match="max_pass"):
        _call(sc, caps, passes={"max_pass": 3})
    with pytest.raises(ValueError, match="candidates has 3 entries"):
        _call(sc, caps, candidates=np.ones(3, bool))
    with pytest.raises(ValueError, match="guard_spared has 3 entries"):
        _call(sc, caps, guard_spared=np.ones(3, bool))
    with pytest.raises(ValueError, match="a schedule has no guard"):
        _call(
            sc,
            caps,
            schedule=list(DEFAULT_SCHEDULE),
            guard_spared=np.ones(len(sc.obs_c), bool),
        )
    with pytest.raises(ValueError, match="point_at_infinity has 2 entries"):
        _call(sc, caps, point_at_infinity=np.zeros(2, bool))
    with pytest.raises(ValueError, match="translations has"):
        bundle_adjust_point_subset(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec[:-1], sc.pts
        )
    with pytest.raises(ValueError, match=r"quaternions_wxyz must have shape \(n, 4\)"):
        bundle_adjust_point_subset(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats[:, :3], sc.tvec, sc.pts
        )
    bad = sc.obs_c.copy()
    bad[5] = sc.n_cl
    with pytest.raises(ValueError, match="point_indexes"):
        bundle_adjust_point_subset(
            sc.cam, bad, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.pts
        )
    with pytest.raises(ValueError, match="needs a rank"):
        bundle_adjust_point_subset(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.pts, order="rank"
        )
    with pytest.raises(ValueError, match="spread"):
        bundle_adjust_point_subset(
            sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.pts, order="spread"
        )


def test_the_inlier_bound_is_the_callers_and_strict(scene):
    sc, caps = scene, CAPS[1]
    out = _call(sc, caps, schedule=list(DEFAULT_SCHEDULE))
    res = np.asarray(out["residual_norms"])
    given = np.asarray(out["observation_in_adjustment"])
    bound = float(np.sort(res[given])[given.sum() // 2])
    below = int((res < bound).sum())
    # The observation whose residual norm is the bound is not an inlier.
    assert 0 < below < int((res <= bound).sum())
    assert below < out["inlier_count"]
    at_median = _call(sc, caps, schedule=list(DEFAULT_SCHEDULE), inlier_px=bound)
    assert at_median["inlier_count"] == below
    assert at_median["inlier_fraction"] == below / at_median["inlier_denominator"]
