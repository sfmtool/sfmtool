# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the translation-averaging bindings
(``sfmtool.geometry.average_translations`` and its three siblings).

With every rotation held, the camera centres of a graph of pairwise baseline
directions are one linear problem: the true centres are what the objective
sends to zero, so the constellation is the form's own null space. The lengths
the two-view depths state close the freedoms a colinear path leaves, and
cheirality settles the one bit the directions cannot, which of the two
mirror-image constellations has the structure in front of the cameras.
"""

import signal
import threading

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.geometry import (
    average_translations,
    direction_reading,
    orientation_reading,
    relative_lengths,
)
from sfmtool.progress import Event, Progress

TRUE_CENTRES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.1, -0.2],
        [2.1, 0.0, 0.3],
        [3.0, -0.4, 0.1],
        [3.8, 0.5, -0.5],
        [4.9, 0.2, 0.6],
        [5.7, -0.3, 0.0],
        [6.6, 0.1, 0.4],
    ]
)
#: Six frames on one straight line, evenly spaced. Every baseline of it carries
#: the same direction, which is what a camera walking a line produces.
COLINEAR = np.stack([np.array([0.4 * f, 0.0, 0.0]) for f in range(6)])


def _all_pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _graph(centres, pairs, weight=10.0):
    """``(edges, directions, weights)`` for the exact constellation."""
    edges = np.asarray(pairs, np.int64)
    b = centres[edges[:, 1]] - centres[edges[:, 0]]
    d = b / np.linalg.norm(b, axis=1, keepdims=True)
    return edges, np.ascontiguousarray(d), np.full(len(pairs), float(weight))


def _lengths(centres, pairs):
    """The true relative baseline lengths, on one arbitrary common scale."""
    ell = np.array(
        [float(np.linalg.norm(centres[j] - centres[i])) for i, j in pairs], float
    )
    return ell / np.median(ell)


def _shape(centres):
    """The constellation modulo scale and shift: unit pairwise vectors."""
    n = len(centres)
    v = np.stack([centres[j] - centres[i] for i in range(n) for j in range(i + 1, n)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _spacing(cen):
    """Consecutive gaps, over their own largest."""
    gap = np.linalg.norm(cen[1:] - cen[:-1], axis=1)
    return gap / gap.max()


def test_the_constellation_is_read_off_the_forms_null_space():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs)
    cen, lam, res, census = average_translations(
        edges, d, w, n_frames=len(TRUE_CENTRES)
    )
    assert census["solved"]
    assert census["read_off_null"]
    assert census["n_null"] == 1
    assert census["n_free"] == 0
    assert census["n_lengths"] == 0
    assert cen.shape == (len(TRUE_CENTRES), 3)
    assert float(np.abs(_shape(cen) - _shape(TRUE_CENTRES)).max()) < 1e-9
    # Every edge points forward along its own measured direction.
    assert lam.min() > 0
    assert res.max() < 1e-9
    # The shift gauge: the centres are their own mean.
    npt.assert_allclose(cen.mean(axis=0), 0.0, atol=1e-9)


def test_a_colinear_path_does_not_state_its_own_spacing():
    pairs = _all_pairs(len(COLINEAR))
    edges, d, w = _graph(COLINEAR, pairs)
    cen, lam, res, census = average_translations(edges, d, w, n_frames=len(COLINEAR))
    # One null direction per free spacing: six frames on a line have five gaps,
    # one of which the scale gauge fixes, so four are free on top of the
    # constellation's own direction.
    assert census["n_free"] == len(COLINEAR) - 2
    assert not census["read_off_null"]
    # That is more than the scale, so nothing is solved.
    assert not census["solved"]
    assert census["loose_frames"] == list(range(len(COLINEAR)))
    assert cen.shape == (0, 3)
    assert lam.size == 0 and res.size == 0

    # The pairs' own lengths close every one of those freedoms.
    ell = _lengths(COLINEAR, pairs)
    cen, _lam, _res, census = average_translations(
        edges, d, w, ell, w, n_frames=len(COLINEAR)
    )
    assert census["n_free"] == 0
    assert census["n_lengths"] == len(pairs)
    npt.assert_allclose(_spacing(cen), 1.0, atol=1e-6)


def test_the_directions_own_reading_ignores_the_lengths():
    pairs = _all_pairs(len(COLINEAR))
    edges, d, w = _graph(COLINEAR, pairs)
    ell = _lengths(COLINEAR, pairs)
    alone = direction_reading(edges, d, w, len(COLINEAR))
    _c, _l, _r, with_len = average_translations(
        edges, d, w, ell, w, n_frames=len(COLINEAR)
    )
    assert alone["n_free"] == len(COLINEAR) - 2
    assert with_len["n_free"] == 0
    assert alone["lam2_rel"] < with_len["lam2_rel"]
    assert alone["n_lengths"] == 0


def test_a_frame_on_one_lengthless_edge_is_loose():
    # Frame 8 hangs off frame 0 by a single edge and states no length for it,
    # so nothing says how far along that edge it sits.
    centres = np.vstack([TRUE_CENTRES, TRUE_CENTRES[0] + np.array([0.0, 2.0, 0.0])])
    pairs = _all_pairs(len(TRUE_CENTRES)) + [(0, 8)]
    edges, d, w = _graph(centres, pairs)
    ell = _lengths(centres, pairs)
    ell[-1] = np.nan
    cen, lam, res, census = average_translations(
        edges, d, w, ell, w, n_frames=len(centres)
    )
    # What was not solved is NaN.
    assert np.isnan(cen[8]).all() and np.isnan([lam[-1], res[-1]]).all()
    assert np.isfinite(lam[:-1]).all() and np.isfinite(res[:-1]).all()
    assert census["n_loose"] == 1
    assert census["loose_frames"] == [8]
    assert census["read_off_null"]
    assert census["n_lengths"] == len(pairs) - 1
    # The eight frames the graph does determine are still where they belong.
    assert float(np.abs(_shape(cen[:8]) - _shape(TRUE_CENTRES)).max()) < 1e-9
    # The directions alone name the same frame.
    assert direction_reading(edges, d, w, len(centres))["loose_frames"] == [8]


def test_a_frame_far_from_the_others_is_not_loose():
    centres = np.vstack([TRUE_CENTRES[:3], [[30.0, 80.0, -50.0]]])
    edges, d, w = _graph(centres, _all_pairs(4))
    cen, _lam, _res, census = average_translations(edges, d, w, n_frames=4)
    assert census["solved"]
    assert census["loose_frames"] == []
    assert float(np.abs(_shape(cen) - _shape(centres)).max()) < 1e-9


def test_a_contradicted_edge_is_reweighted_out_of_the_solve():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs)
    bad = pairs.index((2, 5))
    tilted = -d[bad] + np.array([0.0, 0.9, 0.0])
    d = d.copy()
    d[bad] = tilted / np.linalg.norm(tilted)
    cen, _lam, res, _census = average_translations(
        edges, d, w, n_frames=len(TRUE_CENTRES)
    )
    assert int(np.argmax(res)) == bad
    assert float(np.abs(_shape(cen) - _shape(TRUE_CENTRES)).max()) < 5e-2


def test_a_graph_stating_no_baseline_solves_nothing():
    edges = np.array([[0, 1], [1, 2]], np.int64)
    d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cen, lam, res, census = average_translations(edges, d, np.zeros(2), n_frames=3)
    assert not census["solved"]
    assert cen.shape == (0, 3)
    assert lam.size == 0 and res.size == 0


def test_the_call_repeats_itself_bit_for_bit():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs)
    a = average_translations(edges, d, w, n_frames=len(TRUE_CENTRES))
    b = average_translations(edges, d, w, n_frames=len(TRUE_CENTRES))
    for x, y in zip(a[:3], b[:3]):
        assert x.tobytes() == y.tobytes()
    assert a[3] == b[3]


def test_fortran_order_inputs_are_accepted():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs)
    c_order = average_translations(edges, d, w, n_frames=len(TRUE_CENTRES))
    f_order = average_translations(
        np.asfortranarray(edges),
        np.asfortranarray(d),
        w,
        n_frames=len(TRUE_CENTRES),
    )
    npt.assert_array_equal(c_order[0], f_order[0])
    assert f_order[0].flags["C_CONTIGUOUS"]


# ── Relative lengths ──────────────────────────────────────────────────────

#: Four frames on a line at deliberately UNEVEN spacing, so the lengths carry
#: something the directions cannot: every baseline of them points the same way.
SPACED = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [4.0, 0.0, 0.0]])
CLOUD = np.stack(
    [
        np.linspace(-6.0, 6.0, 40),
        np.linspace(-4.0, 4.0, 40),
        -np.linspace(9.0, 30.0, 40),
    ],
    axis=1,
)


def _depth_rows(centres=SPACED, point_shift=0):
    """One row per (edge, frame, point), depths in units of the edge's own
    baseline. ``point_shift`` moves edge zero's points out of everyone else's
    numbering, which is how a lone edge is built."""
    pairs = _all_pairs(len(centres))
    ee, ff, pp, zz = [], [], [], []
    for e, (i, j) in enumerate(pairs):
        base = float(np.linalg.norm(centres[j] - centres[i]))
        shift = point_shift if e == 0 else 0
        for k, (frame, centre) in enumerate(((i, centres[i]), (j, centres[j]))):
            del k
            z = np.linalg.norm(CLOUD - centre, axis=1) / base
            ee.append(np.full(len(CLOUD), e, np.int64))
            ff.append(np.full(len(CLOUD), frame, np.int64))
            pp.append(np.arange(len(CLOUD), dtype=np.int64) + shift)
            zz.append(z)
    return (
        np.concatenate(ee),
        np.concatenate(ff),
        np.concatenate(pp),
        np.concatenate(zz),
    )


def test_the_depths_state_the_ratio_of_the_baselines():
    pairs = _all_pairs(len(SPACED))
    ell, spread, tied = relative_lengths(*_depth_rows(), len(pairs))
    truth = _lengths(SPACED, pairs)
    assert np.isfinite(ell).all()
    npt.assert_allclose(ell / np.median(ell), truth, rtol=1e-9)
    # The fit explains its own rows, so the scatter it leaves is nothing.
    assert float(np.nanmax(spread)) < 1e-9
    assert int(tied.min()) > 0


def test_an_edge_that_shares_no_point_states_no_length():
    pairs = _all_pairs(len(SPACED))
    ell, _spread, tied = relative_lengths(*_depth_rows(point_shift=10_000), len(pairs))
    assert not np.isfinite(ell[0])
    assert tied[0] == 0
    assert np.isfinite(ell[1:]).all()


def test_a_graph_with_no_tied_row_states_nothing():
    ee = np.array([0, 0, 0, 1, 1, 1], np.int64)
    ff = np.array([0, 0, 0, 1, 1, 1], np.int64)
    pp = np.array([0, 1, 2, 3, 4, 5], np.int64)
    zz = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ell, spread, tied = relative_lengths(ee, ff, pp, zz, 2)
    assert np.isnan(ell).all()
    assert np.isnan(spread).all()
    npt.assert_array_equal(tied, [0, 0])


def test_an_edge_below_the_tie_floor_states_no_length():
    # Two edges share exactly two rows, which is under the floor of three.
    ee = np.array([0, 0, 0, 1, 1, 1], np.int64)
    ff = np.array([0, 0, 0, 0, 0, 0], np.int64)
    pp = np.array([0, 1, 7, 0, 1, 8], np.int64)
    zz = np.array([1.0, 2.0, 3.0, 2.0, 4.0, 6.0])
    ell, _spread, tied = relative_lengths(ee, ff, pp, zz, 2)
    npt.assert_array_equal(tied, [2, 2])
    assert np.isnan(ell).all()
    # At a floor of two the same graph does state its ratio.  Edge one reads
    # the shared points at twice edge zero's depth, and a depth is in units of
    # its own baseline, so edge one's baseline is half as long.
    ell, _spread, _tied = relative_lengths(ee, ff, pp, zz, 2, min_tied=2)
    assert np.isfinite(ell).all()
    npt.assert_allclose(ell[1] / ell[0], 0.5, rtol=1e-9)


# ── Orientation ───────────────────────────────────────────────────────────

N_FRAMES = 5
TOL = np.radians(0.5)


def _constellation():
    """Frames along a short arc, points in front of every one of them."""
    centres = np.stack([np.array([0.6 * f, 0.0, 0.0]) for f in range(N_FRAMES)])
    pts = np.stack(
        [np.linspace(-2.0, 2.0, 9), np.linspace(-1.0, 1.0, 9), np.full(9, -6.0)],
        axis=1,
    )
    rays, pof, fof = [], [], []
    for f in range(N_FRAMES):
        d = pts - centres[f]
        rays.append(d / np.linalg.norm(d, axis=1, keepdims=True))
        pof.append(np.arange(len(pts), dtype=np.int64))
        fof.append(np.full(len(pts), f, np.int64))
    return (
        centres,
        np.concatenate(rays),
        np.concatenate(pof),
        np.concatenate(fof),
    )


def test_the_right_way_up_reads_positive():
    centres, rays, pof, fof = _constellation()
    got = orientation_reading(centres, rays, pof, fof, TOL)
    assert got["angw"] > 0
    assert got["obs_frac"] == 1.0
    assert got["margin_frac"] == 1.0
    assert got["pts"] == 9
    assert got["behind"] == 0
    assert got["thin"] == 0


def test_the_reading_is_exactly_antisymmetric_under_reflection():
    centres, rays, pof, fof = _constellation()
    up = orientation_reading(centres, rays, pof, fof, TOL)
    down = orientation_reading(-centres, rays, pof, fof, TOL)
    assert down["angw"] == -up["angw"]
    assert down["obs_front"] == up["obs_total"] - up["obs_front"]
    assert down["margin_frac"] == up["margin_frac"]


# ── Input validation ──────────────────────────────────────────────────────


def test_the_averaging_inputs_are_checked():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs)
    n = len(TRUE_CENTRES)
    nan_weight = w.copy()
    nan_weight[2] = np.nan
    negative_weight = w.copy()
    negative_weight[3] = -1.0
    past_u32 = edges.copy()
    past_u32[1, 1] = 2**32 + 1
    for edge_rows, dirs, weights, n_frames, message in [
        (edges[:, :1].copy(), d, w, n, r"edges must have shape \(n_edge, 2\)"),
        (edges, d[:, :2].copy(), w, n, r"directions must have shape \(n_edge, 3\)"),
        (edges, d, w, 3, "edge index 3 at row 2 is outside n_frames = 3"),
        (-edges, d, w, n, "edge index -1 at row 0 is outside n_frames = 8"),
        (past_u32, d, w, n, "edge index 4294967297 at row 1 is outside n_frames = 8"),
        (edges, 2.0 * d, w, n, "direction row 0 has norm .*, which is not unit"),
        (
            edges,
            d[:-1].copy(),
            w,
            n,
            "directions must hold three components per edge, got 81 values for 28 edges",
        ),
        (
            edges,
            d,
            w[:-1].copy(),
            n,
            "weights must have one entry per edge, got 27 for 28 edges",
        ),
        (edges, d, nan_weight, n, r"weights\[2\] = NaN is negative or not finite"),
        (edges, d, negative_weight, n, r"weights\[3\] = -1 is negative or not finite"),
        (edges, d, np.full(28, 1e308), n, "the form built from them overflows"),
        (edges, d, w, 2**62, "exceeds the 4096 frames"),
        (
            np.array([[0, 0]], np.int64),
            d[:1],
            w[:1],
            n,
            "edge row 0 joins frame 0 to itself",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            average_translations(edge_rows, dirs, weights, n_frames=n_frames)
        with pytest.raises(ValueError, match=message):
            direction_reading(edge_rows, dirs, weights, n_frames)
    with pytest.raises(ValueError, match="rounds must be at least one"):
        average_translations(edges, d, w, n_frames=n, rounds=0)
    with pytest.raises(ValueError, match="^lengths must .* got 27 for 28 edges"):
        average_translations(edges, d, w, w[:-1].copy(), w, n_frames=n)
    with pytest.raises(ValueError, match="length_weights must .* got 27 for 28 edges"):
        average_translations(edges, d, w, w, w[:-1].copy(), n_frames=n)


def test_magnitudes_the_solve_cannot_carry_are_refused():
    # A finite form whose eigenvalues are NaN.
    with pytest.raises(ValueError, match="the solve gives values that are not finite"):
        average_translations(
            np.array([[0, 1], [1, 2], [2, 3], [3, 4]], np.int64),
            np.array(
                [[-0.6341728218585901, 0.7046374468562167, -0.31829373305779257]] * 4
            ),
            np.array([1.0, 1e-100, 1e-100, 1e-100]),
            np.array([6.801001477850509e35, 1.0, 1.0, 1.0]),
            np.array([6.0912350028708e56, 1e-100, 1e-100, 1e-100]),
            n_frames=5,
            rounds=3,
        )
    pairs = _all_pairs(len(TRUE_CENTRES))
    graph = _graph(TRUE_CENTRES, pairs)
    ell = _lengths(TRUE_CENTRES, pairs)
    ones = np.ones(len(pairs))
    for lengths, length_weights, message in [
        (1e160 * ell, 1e-10 * ones, "the form built from them overflows"),
        (1e-170 * ell, ones, "the scale of the lengths underflow"),
    ]:
        with pytest.raises(ValueError, match=message):
            average_translations(*graph, lengths, length_weights, n_frames=8)


def test_only_the_ratios_of_the_weights_matter():
    pairs = _all_pairs(len(TRUE_CENTRES))
    edges, d, w = _graph(TRUE_CENTRES, pairs, weight=1.0)
    centres, *_, census = average_translations(edges, d, w, n_frames=8)
    small, *_, small_census = average_translations(edges, d, w * 2.0**-600, n_frames=8)
    npt.assert_array_equal(small, centres)
    assert small_census["solved"]
    assert small_census["lam_max"] == census["lam_max"] * 2.0**-600


def test_a_stated_length_that_is_no_distance_is_refused():
    pairs = _all_pairs(len(TRUE_CENTRES))
    graph = _graph(TRUE_CENTRES, pairs)
    ell = _lengths(TRUE_CENTRES, pairs)
    ell[4] *= -1.0
    with pytest.raises(ValueError, match=r"lengths\[4\] = -.* is negative or infinite"):
        average_translations(*graph, ell, np.ones(len(ell)), n_frames=8)


def test_the_averaging_reports_its_rounds_and_can_be_cancelled():
    graph = _graph(TRUE_CENTRES, _all_pairs(len(TRUE_CENTRES)))
    events = []
    heard = Progress(events.append)
    average_translations(*graph, n_frames=8, rounds=2, progress=heard)
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    assert counts == [(0, 2, "rounds"), (1, 2, "rounds"), (2, 2, "rounds")]
    progress = Progress()
    direction_reading(*graph, 8, progress=progress)
    assert [p.name for p in progress.collected().phases()] == ["decompose"]

    progress.cancel()
    with pytest.raises(InterruptedError):
        average_translations(*graph, n_frames=8, progress=progress)
    with pytest.raises(InterruptedError):
        direction_reading(*graph, 8, progress=progress)


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


def test_a_signal_stops_the_averaging():
    """A round of this graph takes a few milliseconds, so the rounds asked for
    would take minutes, and the signal arrives in one of the first."""

    def handler(signum, frame):
        raise _Interrupted

    centres = np.random.default_rng(0).normal(size=(40, 3))
    graph = _graph(centres, _all_pairs(40))
    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.1, signal.raise_signal, args=(signal.SIGINT,))
    try:
        timer.start()
        with pytest.raises(_Interrupted):
            average_translations(*graph, n_frames=40, rounds=100_000)
    finally:
        timer.join()
        signal.signal(signal.SIGINT, previous)


def test_a_nan_length_weight_states_no_length():
    edges, d, w = _graph(TRUE_CENTRES, _all_pairs(len(TRUE_CENTRES)))
    length_weights = np.ones(len(w))
    length_weights[4] = np.nan
    *_, census = average_translations(edges, d, w, w, length_weights, n_frames=8)
    assert census["n_lengths"] == len(w) - 1


def test_a_graph_of_no_frames_states_nothing():
    empty = np.zeros((0, 2), np.int64), np.zeros((0, 3)), np.zeros(0)
    centres, _lam, _res, census = average_translations(*empty, n_frames=0)
    assert centres.shape == (0, 3)
    for read in (census, direction_reading(*empty, 0)):
        assert read["solved"] is False
        assert read["lam_max"] == 0.0


def test_the_length_inputs_are_checked():
    ee = np.array([0, 0, 1, 1], np.int64)
    ff = np.zeros(4, np.int64)
    pp = np.array([0, 1, 0, 1], np.int64)
    zz = np.array([1.0, 2.0, 3.0, 4.0])
    for args, message in [
        ((ee, ff, pp, zz, 1), r"edge_of_row\[2\] = 1 is outside \[0, 1\)"),
        ((ee - 1, ff, pp, zz, 2), r"edge_of_row\[0\] = -1 is outside \[0, 2\)"),
        # Point 2**32 is no `u32`, and must not be read as point 0.
        (
            (ee, ff, pp + 2**32, zz, 2),
            r"point_of_row\[0\] = 4294967296 is outside \[0, 4294967296\)",
        ),
        ((ee, ff, pp, zz - 2.0, 2), r"depth_of_row\[0\] = -1 is not finite and pos"),
        (
            (ee, ff[:-1].copy(), pp, zz, 2),
            "frame_of_row must have one entry per row, got 3 for 4 rows",
        ),
        ((ee, ff, pp, zz, 2**62), "n_edges = 4611686018427387904 exceeds 8386560"),
    ]:
        with pytest.raises(ValueError, match=message):
            relative_lengths(*args)


def test_the_orientation_inputs_are_checked():
    centres, rays, pof, fof = _constellation()
    n_ray = len(pof)
    nan_ray = rays.copy()
    nan_ray[1, 0] = np.nan
    nan_centre = centres.copy()
    nan_centre[0, 2] = np.nan
    for args, message in [
        (
            (centres[:, :2].copy(), rays, pof, fof, TOL),
            r"centres must have shape \(n_frame, 3\)",
        ),
        (
            (centres, rays[:, :2].copy(), pof, fof, TOL),
            r"rays_world must have shape \(n_ray, 3\)",
        ),
        (
            (centres, rays, pof, fof[:-1].copy(), TOL),
            f"frame_of_ray must have one entry per ray, got {n_ray - 1} for {n_ray}",
        ),
        (
            (centres, rays[:-1].copy(), pof, fof, TOL),
            f"rays_world must hold .* got {3 * n_ray - 3} values for {n_ray} rays",
        ),
        (
            (centres[:2].copy(), rays, pof, fof, TOL),
            r"frame_of_ray\[\d+\] = 2 is outside \[0, 2\)",
        ),
        (
            (centres, nan_ray, pof, fof, TOL),
            "rays_world row 1 has norm NaN, which is not unit",
        ),
        ((centres, 2.0 * rays, pof, fof, TOL), "rays_world row 0 has norm .* not unit"),
        ((nan_centre, rays, pof, fof, TOL), "centres row 0, which ray 0 is seen from"),
        ((centres, rays, pof, fof, np.nan), "angular_bound is NaN"),
    ]:
        with pytest.raises(ValueError, match=message):
            orientation_reading(*args)
