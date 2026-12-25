# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The adjustment step at several focal lengths
(``sfmtool.geometry.bundle_adjust_point_subset_at_focals``; see
``specs/core/geometry/point-subset-adjustment.md`` § "The adjustment step at
several focals").

The binding is compared, bit for bit, with the lines it replaces in a solver
written in Python, which evaluates poses solved at one focal at another: the
translations times the focal ratio, the triangulation of every point from the
posed images (``triangulate_points`` in its observation form, every rule off),
and the adjustment step (``bundle_adjust_point_subset``: the point subset of
the rows whose point that placed and the fixed-focal adjustment in passes of
those rows) over a denominator selected once per posed set, its inliers
counted again at the bound the focals share. The reference functions below
are those lines, with the rank given per point where that solver scatters a
per-observation rank into one.

Both sides run the same kernels in the same process, on the same rayon pool,
so they are compared for equal bits rather than within a tolerance.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    CameraIntrinsics,
    bundle_adjust_point_subset,
    bundle_adjust_point_subset_at_focals,
)
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import (
    SfmrReconstruction,
    select_point_subset_of_tracks,
    triangulate_points,
)
from tests.conftest import KERRY_PARK_DIR, SEOUL_BULL_DIR

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
KERRY_V02 = KERRY_PARK_DIR / "kerry_park_ground_truth_v02.sfmr"

# The focals evaluated, as ratios to the one the poses were solved at.
RATIOS = (0.9, 1.0, 1.12)


# ── The lines of the Python solver ─────────────────────────────────────────


def _ref_triangulate(obs_c, obs_i, u, quats, tvec, posed, n_cl, cam):
    """Ray-midpoint triangulation of the points from their observations in
    posed images: a point with two or more gets the least-squares point of
    their rays, and any other is NaN. The pose row of an image that is not
    posed is replaced by the identity, since the binding checks every
    quaternion it reads."""
    posed = np.asarray(posed, dtype=bool)
    q = np.zeros((len(posed), 4))
    q[:, 0] = 1.0
    if posed.any():
        q[posed] = np.asarray(quats)[posed]
    translations = np.ascontiguousarray(tvec, dtype=np.float64)
    sel = posed[obs_i]
    out = triangulate_points(
        uv=np.ascontiguousarray(u[sel], dtype=np.float64),
        obs_image=np.ascontiguousarray(obs_i[sel], dtype=np.uint32),
        obs_point=np.ascontiguousarray(obs_c[sel], dtype=np.uint32),
        camera=cam,
        quaternions_wxyz=q,
        translations=translations,
        n_points=int(n_cl),
    )
    return np.ascontiguousarray(np.asarray(out["xyzw"])[:, :3])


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


def _ref_scan_candidate(sc, caps, f_try, nfev, quats=None, **kwargs):
    """One focal of the solver's scan: rescale the translations, triangulate
    again, and run the adjustment step at the fixed focal, with ``kwargs``
    added to its settings. ``quats`` are the rotations the triangulation
    reads, where they are not the scene's."""
    scale = f_try / sc.f_probe
    tv_t = sc.tvec * scale
    cam = sc.cam_at(f_try)
    p_t = _ref_triangulate(
        sc.obs_c,
        sc.obs_i,
        sc.u,
        sc.quats if quats is None else quats,
        tv_t,
        sc.posed,
        sc.n_cl,
        cam,
    )
    out = bundle_adjust_point_subset(
        cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, tv_t, p_t,
        max_points=caps[0], max_observations_per_image=caps[1],
        min_observations_per_image=0, min_track_length=2, order="rank",
        rank=sc.rank, images=sc.posed, free_points_cross=False, max_iters=nfev,
        **kwargs,
    )  # fmt: skip
    out["translation_scale"] = scale
    return {"scale": scale, "triangulated": p_t, "out": out}


# ── Data ───────────────────────────────────────────────────────────────────


class _Scene:
    """The observations of one camera of a ground truth and its poses, as
    poses solved at that camera's focal, with two thirds of the camera's
    images posed."""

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
        self.f_probe = float(self.cam.to_dict()["parameters"]["focal_length"])
        self.n_img = recon.image_count
        self.n_cl = recon.point_count
        self.quats = np.ascontiguousarray(recon.quaternions_wxyz)
        self.tvec = np.ascontiguousarray(recon.translations)
        images = np.flatnonzero(camera_of_image == 0)
        self.posed = np.zeros(self.n_img, bool)
        self.posed[images[: 2 * len(images) // 3]] = True
        # Longest tracks first, ties by point index.
        self.rank = -np.bincount(self.obs_c, minlength=self.n_cl).astype(np.float64)
        self.focals = [ratio * self.f_probe for ratio in RATIOS]

    def cam_at(self, f):
        """The scene's camera with its focal replaced: the caller's camera at
        a focal, every other parameter as it was."""
        d = self.cam.to_dict()
        d["parameters"]["focal_length"] = float(f)
        return CameraIntrinsics.from_dict(d)


@pytest.fixture(
    scope="module", params=[BULL_V02, KERRY_V02], ids=["pinhole", "fisheye"]
)
def scene(request):
    return _Scene(request.param)


# The caps of the solver the reference lines come from, which do not bind on
# these scenes, and a pair that binds.
CAPS = [(3000, 250), (120, 40)]


def _call(sc, caps, focals, **kwargs):
    """The binding with the reference's selection and adjustment settings."""
    kwargs.setdefault("free_points_cross", False)
    kwargs.setdefault("max_iters", 25)
    kwargs.setdefault("images", sc.posed)
    return bundle_adjust_point_subset_at_focals(
        [sc.cam_at(f) for f in focals],
        sc.cam,
        sc.obs_c,
        sc.obs_i,
        sc.u,
        sc.quats,
        sc.tvec,
        sc.n_cl,
        max_points=caps[0],
        max_observations_per_image=caps[1],
        min_observations_per_image=0,
        min_track_length=2,
        order="rank",
        rank=sc.rank,
        **kwargs,
    )


_ARRAYS = (
    "quaternions_wxyz",
    "translations",
    "points",
    "point_at_infinity",
    "observation_in_adjustment",
    "residual_norms",
)
_SCALARS = (
    "translation_scale",
    "inlier_count",
    "inlier_denominator",
    "inlier_fraction",
)


def _assert_same_result(a, b):
    """Two results of the binding hold the same bits."""
    for key in _ARRAYS:
        assert np.asarray(a[key]).tobytes() == np.asarray(b[key]).tobytes(), key
    for key in _SCALARS:
        assert a[key] == b[key], key
    assert a["camera"].to_dict() == b["camera"].to_dict()
    assert a["free_point_decision"] == b["free_point_decision"]


def _own_count(out, bound):
    """The inlier count of one result under ``bound``: the observations it
    was given, but those the passes left set aside, under the bound."""
    counted = np.asarray(out["observation_in_adjustment"]).copy()
    counted[out["passes"]["set_aside"]] = False
    return int((counted & (np.asarray(out["residual_norms"]) < bound)).sum())


def _assert_same_own(a, b):
    """Two results of the binding hold the same bits in every number that is
    the focal's own: all but the inlier bound, count and fraction."""
    for key in _ARRAYS:
        assert np.asarray(a[key]).tobytes() == np.asarray(b[key]).tobytes(), key
    for key in ("translation_scale", "inlier_denominator"):
        assert a[key] == b[key], key
    assert a["camera"].to_dict() == b["camera"].to_dict()
    assert a["passes"]["sigma_px"] == b["passes"]["sigma_px"]
    for key in ("set_aside", "points_set_aside"):
        assert a["passes"][key].tobytes() == b["passes"][key].tobytes(), key


# ── The binding against the solver's lines ─────────────────────────────────


@pytest.mark.parametrize("caps", CAPS, ids=["solver-caps", "binding-caps"])
@pytest.mark.parametrize("nfev", [25, 60], ids=["coarse", "refit"])
def test_matches_rescale_triangulation_and_adjustment(scene, caps, nfev):
    # Each result is the adjustment step's binding on the rescaled poses and
    # the points triangulated at its focal, its inliers counted again at five
    # times the smallest noise level any focal ended at.
    sc = scene
    denom = _ref_ba_selection(
        sc.posed, sc.obs_c, sc.obs_i, sc.rank, sc.n_cl, caps, min_track_length=1
    )
    outs = _call(sc, caps, sc.focals, max_iters=nfev)
    assert len(outs) == len(sc.focals)
    sigmas = [out["passes"]["sigma_px"] for out in outs]
    bound = 5.0 * min(sigmas)
    fractions = []
    for f_try, out in zip(sc.focals, outs):
        ref = _ref_scan_candidate(sc, caps, f_try, nfev)
        _assert_same_own(out, ref["out"])
        assert out["translation_scale"] == ref["scale"]
        assert out["camera"].to_dict() == sc.cam_at(f_try).to_dict()
        assert out["inlier_denominator"] == int(denom.sum())
        assert ref["out"]["inlier_denominator"] == int(denom.sum())
        assert out["inlier_bound_px"] == bound
        assert out["inlier_count"] == _own_count(ref["out"], bound)
        assert out["inlier_fraction"] == out["inlier_count"] / int(denom.sum())
        assert not np.asarray(out["point_at_infinity"]).any()
        assert out["free_point_decision"] is None
        fractions.append(out["inlier_fraction"])

        # The comparison is of an evaluation that did something: the scale
        # moved the translations (but at the solved focal), the triangulation
        # left points unplaced, and the adjustment moved poses and points.
        unposed = ~sc.posed
        assert (
            np.asarray(out["translations"])[unposed].tobytes()
            == (sc.tvec * ref["scale"])[unposed].tobytes()
        )
        assert not np.array_equal(
            np.asarray(out["translations"])[sc.posed],
            (sc.tvec * ref["scale"])[sc.posed],
        )
        triangulated = ref["triangulated"]
        placed = ~np.isnan(triangulated[:, 0])
        assert 0 < placed.sum() < sc.n_cl
        points = np.asarray(out["points"])
        moved = placed & ~np.isnan(points[:, 0])
        assert not np.array_equal(points[moved], triangulated[moved])
        if caps == CAPS[1]:
            # The caps bind: no image is given more than its cap.
            live = np.asarray(out["observation_in_adjustment"])
            assert np.bincount(sc.obs_i[live]).max() == caps[1]
    # The adjustment at the solved focal fits most of the reference
    # selection's rows; one at another focal, counted under the same bound,
    # may fit few of them, but some.
    assert 0.5 < fractions[1] <= 1.0, fractions
    assert all(0.0 < fraction <= 1.0 for fraction in fractions), fractions
    if caps == CAPS[0] and nfev == 25:
        # The focal the poses were solved at fits best: the smallest noise
        # level and the largest inlier fraction, by a margin.
        assert sigmas[1] == min(sigmas)
        assert all(
            fractions[1] > f + 0.02 for k, f in enumerate(fractions) if k != 1
        ), fractions


def test_the_triangulation_reads_the_rotations_as_given(scene):
    # The adjustment starts from each rotation normalised and the
    # triangulation reads it as given. A reference that triangulated from
    # normalised rotations instead gives other bits on these scenes, so the
    # equality the test above asserts tells the two apart. The consensus
    # start, which places every point again before the first solve, is off,
    # so that the points the adjustment starts from are the triangulation's.
    sc, caps = scene, CAPS[0]
    normalised = sc.quats / np.sqrt((sc.quats * sc.quats).sum(axis=1))[:, None]
    assert normalised[sc.posed].tobytes() != sc.quats[sc.posed].tobytes()
    f_try = sc.focals[0]
    no_start = {"passes": {"consensus_start": False}}
    out = _call(sc, caps, [f_try], **no_start)[0]
    as_given = _ref_scan_candidate(sc, caps, f_try, 25, **no_start)
    from_normalised = _ref_scan_candidate(
        sc, caps, f_try, 25, quats=normalised, **no_start
    )
    assert (
        from_normalised["triangulated"].tobytes() != as_given["triangulated"].tobytes()
    )
    points = np.asarray(out["points"]).tobytes()
    assert points == np.asarray(as_given["out"]["points"]).tobytes()
    assert points != np.asarray(from_normalised["out"]["points"]).tobytes()


def test_a_focal_evaluated_with_others_is_the_focal_evaluated_alone(scene):
    # Every number but the inlier count is the focal's own; the count is at
    # the bound the focals evaluated together share.
    sc, caps = scene, CAPS[1]
    together = _call(sc, caps, sc.focals)
    for f_try, out in zip(sc.focals, together):
        alone = _call(sc, caps, [f_try])
        assert len(alone) == 1
        _assert_same_own(out, alone[0])
        assert alone[0]["inlier_bound_px"] == 5.0 * alone[0]["passes"]["sigma_px"]
        assert out["inlier_count"] == _own_count(alone[0], out["inlier_bound_px"])
    # In another order, and with a focal given twice.
    again = _call(sc, caps, [sc.focals[2], sc.focals[0], sc.focals[2]])
    _assert_same_own(again[0], together[2])
    _assert_same_own(again[1], together[0])
    _assert_same_own(again[2], together[2])
    # The results differ from one focal to the next.
    assert (
        np.asarray(together[0]["points"]).tobytes()
        != np.asarray(together[2]["points"]).tobytes()
    )


# ── The binding's own contract ─────────────────────────────────────────────


def test_returns_new_arrays_and_changes_no_argument(scene):
    sc = scene
    before = [a.copy() for a in (sc.quats, sc.tvec, sc.obs_c, sc.obs_i, sc.u)]
    outs = _call(sc, CAPS[0], sc.focals[:2])
    for a, b in zip((sc.quats, sc.tvec, sc.obs_c, sc.obs_i, sc.u), before):
        assert a.tobytes() == b.tobytes()
    assert isinstance(outs, list)
    for out in outs:
        assert np.asarray(out["quaternions_wxyz"]).shape == (sc.n_img, 4)
        assert np.asarray(out["translations"]).shape == (sc.n_img, 3)
        assert np.asarray(out["points"]).shape == (sc.n_cl, 3)
        assert np.asarray(out["point_at_infinity"]).shape == (sc.n_cl,)
        assert np.asarray(out["residual_norms"]).shape == (len(sc.obs_c),)
    assert _call(sc, CAPS[0], []) == []


def test_the_storage_decision_is_read_when_the_crossing_is_on(scene):
    sc = scene
    out = _call(sc, CAPS[0], [sc.f_probe], free_points_cross=True)[0]
    assert out["free_point_decision"]["decided"] is True
    flags = np.asarray(out["point_at_infinity"])
    points = np.asarray(out["points"])
    # A flagged row is a unit direction, and an unplaced row is not flagged.
    assert not flags[np.isnan(points[:, 0])].any()
    if flags.any():
        np.testing.assert_allclose(np.linalg.norm(points[flags], axis=1), 1.0)
        assert out["free_point_decision"]["to_direction"] == int(flags.sum())


def test_reports_through_a_progress_and_gives_the_same_result(scene):
    sc = scene
    plain = _call(sc, CAPS[1], sc.focals)
    events = []
    outs = _call(sc, CAPS[1], sc.focals, progress=Progress(on_event=events.append))
    for out, ref in zip(outs, plain):
        _assert_same_result(out, ref)
    top = [e.phase for e in events if isinstance(e, Event.Enter) and e.depth == 0]
    assert top == ["Select reference observations", "Adjust at each focal"]
    # The focals finished are counted in increasing order, up to all three.
    counts = [
        e.done for e in events if isinstance(e, Event.Count) and e.unit == "focals"
    ]
    assert counts == sorted(set(counts))
    assert counts[-1] == 3


def test_stops_when_its_progress_is_cancelled(scene):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        _call(scene, CAPS[0], scene.focals, progress=progress)


def test_refused_input_raises_value_error(scene):
    sc, caps = scene, CAPS[0]
    for bad in (0.0, -sc.f_probe, float("nan"), float("inf")):
        # No camera can be built with one, so none reaches the adjustment.
        with pytest.raises(ValueError, match="invalid parameter 'focal_length'"):
            _call(sc, caps, [sc.f_probe, bad])
    # The adjustment takes no schedule, and the track test's setting is the
    # passes'.
    for removed in ("schedule", "min_track", "inlier_px"):
        with pytest.raises(TypeError, match=removed):
            _call(sc, caps, sc.focals, **{removed: 2.0})
    with pytest.raises(ValueError, match="needs a rank"):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.n_cl,
            order="rank",
        )  # fmt: skip
    with pytest.raises(ValueError, match="spread"):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.n_cl,
            order="spread",
        )  # fmt: skip
    with pytest.raises(ValueError, match="translations has"):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec[:-1], sc.n_cl
        )
    with pytest.raises(ValueError, match=r"quaternions_wxyz must have shape \(n, 4\)"):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats[:, :3], sc.tvec, sc.n_cl
        )  # fmt: skip
    with pytest.raises(ValueError, match="point_indexes"):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec, sc.n_cl - 1
        )
    # A point count above its cap, and a count within the cap whose product
    # with the number of cameras is above its bound. Both are refused before
    # anything of that size is allocated.
    for point_count in (2**21 + 1, 2**27 + 1):
        with pytest.raises(ValueError) as refused:
            bundle_adjust_point_subset_at_focals(
                [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats, sc.tvec,
                point_count,
            )  # fmt: skip
        assert str(refused.value) == (
            f"there are {point_count} points, more than the 2097152 the adjustment "
            "at several focals takes"
        )
    for point_count, camera_count in ((2**21, 5), (2**20 + 1, 8)):
        with pytest.raises(ValueError) as refused:
            bundle_adjust_point_subset_at_focals(
                [sc.cam] * camera_count, sc.cam, sc.obs_c, sc.obs_i, sc.u, sc.quats,
                sc.tvec, point_count,
            )  # fmt: skip
        assert str(refused.value) == (
            f"there are {point_count} points and {camera_count} cameras, and the "
            "adjustment at several focals takes at most 8388608 points times cameras"
        )
    with pytest.raises(ValueError, match="image flags"):
        _call(sc, caps, sc.focals, images=sc.posed[:-1])

    # A posed image's rotation must be one; the row of an image that is not
    # posed is not triangulated with, so it is not checked.
    posed_image = int(np.flatnonzero(sc.posed)[0])
    unposed_image = int(np.flatnonzero(~sc.posed)[0])
    scaled = sc.quats.copy()
    scaled[posed_image] *= 1.001
    with pytest.raises(
        ValueError, match=rf"quaternions_wxyz\[{posed_image}\] has norm"
    ):
        bundle_adjust_point_subset_at_focals(
            [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, scaled, sc.tvec, sc.n_cl,
            images=sc.posed,
        )  # fmt: skip
    scaled = sc.quats.copy()
    scaled[unposed_image] *= 1.001
    out = bundle_adjust_point_subset_at_focals(
        [sc.cam], sc.cam, sc.obs_c, sc.obs_i, sc.u, scaled, sc.tvec, sc.n_cl,
        images=sc.posed,
    )  # fmt: skip
    assert out[0]["inlier_count"] > 0
