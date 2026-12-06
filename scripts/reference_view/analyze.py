# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tune the reference-view rule's parameters against the hand picks.

    pixi run python scripts/reference_view/analyze.py <dir> [--out <file>]
        [--capped-radius-factor <f>] [--first-review]

Reads ``measure.py``'s output in ``<dir>`` and prints:

1. The check that ``choose``, the rule written again in Python below, gives
   the Rust rule's pick and costs at its defaults on every track.
2. The seeded split of the hand-picked cases into a tuning and a held-out
   half, stratified by dataset.
3. A sweep of each parameter alone from the starting values, and per
   parameter a candidate: the middle of the run of values tied best on the
   tuning half by the lenient count and then the exact count, or the starting
   value where it lies in such a run. A candidate is kept only where the
   held-out half scores at least as well on both counts and better on one.
4. The forms of the angle factor (``angle_factors``: the rule's
   ``1 + k·tan θ``, ``1 / cos^p θ``, ``1 + k·tan φ`` with ``φ`` the median
   angle to the other views' rays, and the quadrature the rule replaced),
   each swept, with the hand-pick counts, the ground truths' error, the pool
   picks that change against the quadrature and the previous rule, and the
   value each form's procedure chooses.
5. The counts for the starting values, ``angle_weight = 0``, the quadrature,
   no step (``capped_radius_factor = 1``), ``agreement_band = 0.075``, the
   chosen values where they differ and the previous rule of gates, on each
   half and on all: exact, lenient, and lenient within ``--angle-bound``
   degrees of an accepted view's viewing angle, and the two-sided lenient
   count; then the same counts on the cases the second review showed and on
   those it did not.
6. The agreement penalty read on blur-matched pair ZNCC beside the plain one.
7. The pool: picks that change between two rules, and the term of the second
   rule's costs the first rule's pick loses on.
8. The ground truths: for the tracks whose pick changes, the error of the
   other views aligned to each pick's tile, against the projection of the
   point, and the mean error over every track as some parameters are swept.
9. What the pool's readings exercise, and the points with no eligible view.
10. The step on a radius read at the cap (``capped_radius_factor``): the
    rows and tracks it can act on, each pool track whose pick is a capped
    view over an uncapped one and the factor at which that pick flips, and
    per factor the hand-pick counts, the pool picks that change against no
    step, and the ground-truth picks that change, with the other views'
    error aligned to each.
11. The cells the cell check judges: the view-cells it does not judge
    because the view's own tile holds no texture there (both semi-axes of the
    cell's self-similarity ellipse at the cap) or has a sample off the
    photograph, read from each row's ``pair_zncc_grid``, ``cell_axes`` and
    ``cell_off_photo``; the cell deficits recomputed with each exclusion, with
    none (the check before it left any cell out) and with the cells of no
    texture also left out of the typical agreement; the pool and hand-pick
    picks and the ground-truth alignment each gives; and the cells of the
    maintainer's survey (``cell_survey.json``) by the cause named.

The starting values are ``ReferenceViewOptions``' defaults, with
``--capped-radius-factor`` in place of the default ``capped_radius_factor``
where it is given (``1`` reproduces the tables measured before the step on a
radius at the cap); section 1 always checks against the defaults.

Each scored case has a set of **accepted** views (``cases.json``'s
``accept``): by default those of the second review (2026-10-11), one view
for a pick and two for a tie, with a case the second review found no single
best view for left out; with ``--first-review``, the first review's hand pick
alone on every case it picked, which reproduces the tables made before the
second review. A case is matched **exactly** when the rule picks an accepted
row, and **leniently** when it picks a row at most 0.1 grid px blurrier
(semi-major axis) and at most 0.05 less typical (pair ZNCC) than some
accepted row.

The second review showed only the cases where the rule at its defaults of
that day picked another view than the hand pick, so a setting that picks a
view neither review accepted or was shown, on a case the rule then got
right, is never credited. Each count is printed with the number of cases
whose pick is such an **unreviewed** view (``score_picks``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

CASES = Path(__file__).resolve().parent / "cases.json"
SURVEY = Path(__file__).resolve().parent / "cell_survey.json"
TERMS = (
    "sharpness",
    "capped_radius",
    "angle",
    "agreement",
    "cells",
    "coverage",
    "clipped",
)


@dataclass(frozen=True)
class Options:
    """``ReferenceViewOptions``, field for field."""

    angle_weight: float = 0.25
    capped_radius_factor: float = 1.5
    agreement_band: float = 0.15
    agreement_scale: float = 0.15
    cell_deficit_band: float = 0.3
    cell_deficit_scale: float = 0.3
    coverage_band: float = 0.99
    coverage_scale: float = 0.03
    clipped_band: float = 0.05
    clipped_scale: float = 0.05
    clipped_surface_share: float = 0.15
    min_coverage: float = 0.9
    unread_radius: float = 1.0


# The starting values; ``main`` replaces ``capped_radius_factor`` where
# ``--capped-radius-factor`` is given.
START = Options()

# The cap a row's radius was read with where its row does not carry one
# (``measure.py`` before it recorded ``max_radius``): the bench reads with
# ``SelfSimilarityParams::default()``, whose ``max_radius`` is 3.
DEFAULT_MAX_RADIUS = 3.0

# The values each parameter is swept over, the others held.
SWEEP = {
    "angle_weight": [
        0.0,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.5,
        0.6,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
    ],
    "capped_radius_factor": [
        1.0,
        1.01,
        1.05,
        1.1,
        1.25,
        1.5,
        1.75,
        2.0,
        2.05,
        2.25,
        2.5,
    ],
    "agreement_band": [
        0.0,
        0.025,
        0.05,
        0.075,
        0.1,
        0.125,
        0.15,
        0.175,
        0.2,
        0.25,
        0.3,
        0.4,
    ],
    "agreement_scale": [
        0.015,
        0.03,
        0.05,
        0.075,
        0.1,
        0.15,
        0.2,
        0.3,
        0.45,
        0.6,
        1.0,
        1.5,
    ],
    "cell_deficit_band": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6],
    "cell_deficit_scale": [0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.5, 3.0],
    "coverage_band": [0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 1.0],
    "coverage_scale": [
        0.003,
        0.006,
        0.01,
        0.015,
        0.02,
        0.03,
        0.045,
        0.06,
        0.09,
        0.15,
        0.3,
    ],
    "clipped_band": [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15],
    "clipped_scale": [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5],
    "clipped_surface_share": [0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0],
    "unread_radius": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
}


# The forms of the angle factor compared (``angle_factors``), and the values
# each is swept over. ``T`` is the rule's form; its values are
# ``SWEEP["angle_weight"]``.
FORMS = {
    "Q": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
    "T": SWEEP["angle_weight"],
    "C": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
    "M": SWEEP["angle_weight"],
}
FORM_NAMES = {
    "Q": "r_eff = √(r² + (c·tan θ)²), σ_n",
    "T": "r · (1 + k·tan θ), k",
    "C": "r / cos^p θ, p",
    "M": "r · (1 + k·tan φ), k",
}
# The quadrature at σ_n = 3°, the angle term the rule's factor replaced.
QUADRATURE = ("Q", 3.0)


def _finite(v):
    return v if v is not None and math.isfinite(v) else None


def _angle(v):
    a = v["viewing_angle_deg"]
    return None if a is None or math.isnan(a) else a


def _capped(v):
    """Whether a row's own radius reads at the cap it was read with, a lower
    bound ("this far or further")."""
    r = _finite(v["semi_major"])
    cap = v.get("max_radius")
    cap = DEFAULT_MAX_RADIUS if cap is None else cap
    return r is not None and r >= cap


def _hinge(x, band, scale):
    return 1.0 + max(x - band, 0.0) / scale


def _ray_angle(a, b):
    """The angle between two unit rays, in degrees."""
    d = sum(x * y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def angle_factors(rows, pick_from, o: Options, form=None):
    """Per row of ``pick_from``, its angle factor.

    ``form`` is ``None`` for the Rust rule's, ``1 + k·tan θ`` with ``k`` the
    ``angle_weight``, or one of the forms the rule's was chosen from, as
    ``(name, value)``:

    - ``("T", k)``: ``1 + k·tan θ``, the rule's form at another weight;
    - ``("C", p)``: ``1 / cos^p θ``;
    - ``("M", k)``: ``1 + k·tan φ``, ``φ`` the median angle between the
      row's ray (patch centre to camera centre, ``measure.py``'s ``ray``) and
      each other eligible row's; ``0`` for a row with no other ray to compare
      with. For a patch at infinity every ray is minus the patch's bearing,
      so every ``φ`` is ``0`` and every factor ``1``;
    - ``("Q", σ_n)``: the quadrature the rule replaced, ``√(r² + (c·tan θ)²)
      / r`` with ``c = (R/√12)·σ_n`` (``σ_n`` in degrees). It reads the
      radius, so ``choose`` computes it, and it is not handled here.

    A row with no reading takes the largest factor among the rows of
    ``pick_from`` that have one, or ``1`` where none has."""
    name, value = ("T", o.angle_weight) if form is None else form
    own = {}
    for i in pick_from:
        a = _angle(rows[i])
        if name == "T" and a is not None:
            own[i] = 1.0 + value * math.tan(math.radians(max(a, 0.0)))
        elif name == "C" and a is not None:
            own[i] = math.cos(math.radians(max(a, 0.0))) ** -value
        elif name == "M" and rows[i].get("ray") is not None:
            others = [
                _ray_angle(rows[i]["ray"], rows[j]["ray"])
                for j in pick_from
                if j != i and rows[j].get("ray") is not None
            ]
            phi = float(np.median(others)) if others else 0.0
            own[i] = 1.0 + value * math.tan(math.radians(phi))
    unread = max(own.values()) if own else 1.0
    return {i: own.get(i, unread) for i in pick_from}


def choose(rows, resolution, o: Options, pair_key="pair_zncc", form=None):
    """``choose_reference_view`` over the rule rows of one track: the index
    of the pick (or ``None``), and per row its cost dict or exclusion name.

    ``form`` replaces the angle factor with another form of it, for their
    comparison (``angle_factors``); ``None`` is the Rust rule's."""
    exclusions = []
    for v in rows:
        c = v["coverage"]
        if c is None or math.isnan(c):
            exclusions.append("no_tile")
        elif c < o.min_coverage:
            exclusions.append("coverage")
        elif _angle(v) is not None and _angle(v) >= 90.0:
            exclusions.append("back_facing")
        else:
            exclusions.append(None)
    pick_from = [i for i, e in enumerate(exclusions) if e is None]

    def largest(values):
        values = [x for x in values if x is not None]
        return max(values) if values else None

    unread_radius = largest(_finite(rows[i]["semi_major"]) for i in pick_from)
    if unread_radius is None:
        unread_radius = o.unread_radius
        unread_capped = False
    else:
        # A row with no radius takes the largest one read, and with it the
        # step where that radius is a lower bound.
        unread_capped = any(
            _finite(rows[i]["semi_major"]) == unread_radius and _capped(rows[i])
            for i in pick_from
        )
    best_pair = largest(_finite(rows[i].get(pair_key)) for i in pick_from)

    def shortfall(v):
        p = _finite(v.get(pair_key))
        return None if best_pair is None or p is None else best_pair - p

    unread_shortfall = largest(shortfall(rows[i]) for i in pick_from)
    allowance = clipped_allowance(
        [
            rows[i]["clipped_share"]
            for i in pick_from
            if _finite(rows[i]["clipped_share"]) is not None
        ],
        o,
    )
    quadrature = form is not None and form[0] == "Q"
    if quadrature:
        c = resolution / math.sqrt(12.0) * math.radians(form[1])

        def angle_term(i):
            a = _angle(rows[i])
            return None if a is None else c * math.tan(math.radians(max(a, 0.0)))

        terms = {i: angle_term(i) for i in pick_from}
        unread_term = largest(terms.values()) or 0.0
    else:
        factors = angle_factors(rows, pick_from, o, form)

    costs = []
    for i, (v, exclusion) in enumerate(zip(rows, exclusions)):
        if exclusion is not None:
            costs.append(exclusion)
            continue
        own = _finite(v["semi_major"])
        radius = own if own is not None else unread_radius
        capped = _capped(v) if own is not None else unread_capped
        capped_radius = o.capped_radius_factor if capped else 1.0
        if quadrature:
            term = terms[i] if terms[i] is not None else unread_term
            angle = math.hypot(radius, term) / radius
        else:
            angle = factors[i]
        s = shortfall(v)
        if s is None:
            s = unread_shortfall
        agreement = 1.0 if s is None else _hinge(s, o.agreement_band, o.agreement_scale)
        d = _finite(v["cell_deficit"])
        cells = (
            1.0 if d is None else _hinge(d, o.cell_deficit_band, o.cell_deficit_scale)
        )
        coverage = (
            1.0
            if v["coverage"] is None
            else _hinge(o.coverage_band - v["coverage"], 0.0, o.coverage_scale)
        )
        k = _finite(v["clipped_share"])
        clipped = (
            1.0 if k is None else _hinge(k - allowance, o.clipped_band, o.clipped_scale)
        )
        costs.append(
            dict(
                radius=radius,
                capped_radius=capped_radius,
                angle=angle,
                agreement=agreement,
                cells=cells,
                coverage=coverage,
                clipped=clipped,
                clipped_allowance=allowance,
                cost=radius
                * capped_radius
                * angle
                * agreement
                * cells
                * coverage
                * clipped,
            )
        )

    def tie(i):
        m = _finite(rows[i]["semi_minor"])
        return math.inf if m is None else m

    pick = None
    for i in pick_from:
        if pick is None:
            pick = i
            continue
        cost, best = costs[i]["cost"], costs[pick]["cost"]
        if cost < best or (cost == best and tie(i) < tie(pick)):
            pick = i
    return pick, costs


def clipped_allowance(shares, o: Options):
    """The track's clipping allowance: the excess e of the median clipped
    share over the band, times min(1, e / (surface share - band)); the whole
    excess where the surface share is at or under the band; 0 with no
    share."""
    if not shares:
        return 0.0
    excess = max(float(np.median(shares)) - o.clipped_band, 0.0)
    span = o.clipped_surface_share - o.clipped_band
    return excess * min(1.0, excess / span) if span > 0 else excess


def ln_parts(cost):
    return [
        math.log(cost["radius"]),
        math.log(cost["capped_radius"]),
        math.log(cost["angle"]),
        math.log(cost["agreement"]),
        math.log(cost["cells"]),
        math.log(cost["coverage"]),
        math.log(cost["clipped"]),
    ]


def costliest_term(cost, pick_cost):
    parts = [a - b for a, b in zip(ln_parts(cost), ln_parts(pick_cost))]
    best = None
    for term, part in zip(TERMS, parts):
        if math.isnan(part):
            continue
        if best is None or part > best[1]:
            best = (term, part)
    return None if best is None else best[0]


@dataclass
class Track:
    ds: str
    kind: str
    point: int
    case: str | None
    resolution: int
    rows: list  # the rule rows, in the order the rule read them
    localized: dict | None


def load(directory: Path):
    tracks, all_tracks, eligible = [], [], []
    for path in sorted(directory.glob("*.jsonl")):
        target = all_tracks if path.stem.endswith("-all") else tracks
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if "rows" not in r:
                print(
                    f"  {path.name}: point {r['point']} not measured: {r.get('error')}"
                )
                continue
            rows = [x for x in r["rows"] if x["rule"] is not None]
            target.append(
                Track(
                    r["ds"],
                    r["kind"],
                    r["point"],
                    r["case"],
                    r["resolution"],
                    rows,
                    r.get("localized"),
                )
            )
    for path in sorted(directory.glob("*-eligible.json")):
        eligible.append(json.loads(path.read_text()))
    return tracks, all_tracks, eligible


def check_against_rust(tracks):
    """Section 1: the Python rule against the Rust rule's output, at the Rust
    rule's defaults."""
    picks_differ, costs_differ, worst = [], 0, 0.0
    for t in tracks:
        pick, costs = choose(t.rows, t.resolution, Options())
        rust_pick = next(
            (i for i, x in enumerate(t.rows) if x["rule"]["is_reference"]), None
        )
        if pick != rust_pick:
            picks_differ.append((t.ds, t.point))
        for x, c in zip(t.rows, costs):
            rust = x["rule"]
            if isinstance(c, str):
                if rust["excluded_by"] != c:
                    costs_differ += 1
                continue
            if rust["cost"] is None:
                costs_differ += 1
                continue
            rel = abs(c["cost"] - rust["cost"]) / max(abs(rust["cost"]), 1e-300)
            worst = max(worst, rel)
            if rel > 1e-12:
                costs_differ += 1
            for term in (
                "agreement",
                "cells",
                "coverage",
                "clipped",
                "clipped_allowance",
                "angle",
                "radius",
                "capped_radius",
            ):
                if term not in rust["terms"]:
                    costs_differ += 1
                    continue
                if abs(c[term] - rust["terms"][term]) > 1e-12 * max(1.0, abs(c[term])):
                    costs_differ += 1
    n_rows = sum(len(t.rows) for t in tracks)
    return picks_differ, costs_differ, worst, n_rows


@dataclass
class Case:
    id: str
    ds: str
    track: Track
    hand: int  # index into track.rows of the first review's pick
    accept: frozenset  # the accepted rows
    reviewed: frozenset  # every row a review accepted or was shown
    shown: bool  # whether the second review showed the case


def hand_cases(tracks, cases_path, first_review=False):
    """The scored cases. ``first_review`` scores against the first review's
    hand pick alone and leaves out only its bad tracks; otherwise each case's
    ``accept`` is scored, and a case without one (a bad track, or no single
    best view on the second review) is left out."""
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    by_case = {t.case: t for t in tracks if t.case}
    out, skipped = [], []
    for c in cases:
        if c.get("pick") is None:
            skipped.append((c["id"], c.get("verdict")))
            continue
        if not first_review and not c.get("accept"):
            skipped.append((c["id"], f"second review: {c.get('second_review')}"))
            continue
        t = by_case.get(c["id"])
        if t is None:
            skipped.append((c["id"], "not measured"))
            continue
        hand = next(
            (i for i, x in enumerate(t.rows) if x["image_name"] == c["pick"]), None
        )
        if hand is None:
            skipped.append((c["id"], "hand pick not among the rule's rows"))
            continue
        names = [x["image_name"] for x in t.rows]
        accept = [c["pick"]] if first_review else c["accept"]
        if any(n not in names for n in accept):
            skipped.append((c["id"], "an accepted view not among the rule's rows"))
            continue
        reviewed = {c["pick"], *c.get("accept", []), *c.get("second_shown", [])}
        out.append(
            Case(
                c["id"],
                c["dataset"],
                t,
                hand,
                frozenset(names.index(n) for n in accept),
                frozenset(names.index(n) for n in reviewed if n in names),
                "second_review" in c,
            )
        )
    return out, skipped


def split(cases, seed):
    """A seeded split stratified by dataset: each dataset's cases are shuffled
    and dealt alternately, the first to whichever half is smaller so far."""
    rng = np.random.default_rng(seed)
    tune, held = [], []
    for ds in sorted({c.ds for c in cases}):
        mine = [c for c in cases if c.ds == ds]
        order = rng.permutation(len(mine))
        first, second = (tune, held) if len(tune) <= len(held) else (held, tune)
        for k, i in enumerate(order):
            (first if k % 2 == 0 else second).append(mine[i])
    return tune, held


def score_picks(cases, picks, angle_bound):
    """(exact, lenient, lenient within ``angle_bound``, two-sided lenient,
    unreviewed) counts of ``picks``, one row index (or ``None``) per case.

    Exact is a pick among the case's accepted rows. Lenient is one-sided, as
    the previous rule's tuning read it: the pick is at most 0.1 grid px
    blurrier (semi-major axis) and at most 0.05 less typical (pair ZNCC) than
    some accepted row, so a view as sharp and as typical as it; within
    ``angle_bound`` also asks that the two views' viewing angles differ by at
    most that many degrees. Two-sided bounds both differences by those
    amounts. Unreviewed counts the picks that are none of the rows a review
    accepted or was shown (``Case.reviewed``)."""
    exact = lenient = bounded = two_sided = unreviewed = 0
    for c, pick in zip(cases, picks):
        if pick is None:
            continue
        if pick not in c.reviewed:
            unreviewed += 1
        if pick in c.accept:
            exact += 1
            lenient += 1
            bounded += 1
            two_sided += 1
            continue
        a = c.track.rows[pick]
        lenient_any = bounded_any = two_sided_any = False
        for h in c.accept:
            b = c.track.rows[h]
            if None in (
                a["semi_major"],
                b["semi_major"],
                a["pair_zncc"],
                b["pair_zncc"],
            ):
                continue
            dr = a["semi_major"] - b["semi_major"]
            dz = a["pair_zncc"] - b["pair_zncc"]
            if abs(dr) <= 0.1 and abs(dz) <= 0.05:
                two_sided_any = True
            if dr <= 0.1 and dz >= -0.05:
                lenient_any = True
                if (
                    _angle(a) is not None
                    and _angle(b) is not None
                    and abs(_angle(a) - _angle(b)) <= angle_bound
                ):
                    bounded_any = True
        lenient += lenient_any
        bounded += bounded_any
        two_sided += two_sided_any
    return exact, lenient, bounded, two_sided, unreviewed


def score(cases, o: Options, angle_bound, pair_key="pair_zncc", form=None):
    """``score_picks`` of the rule's picks at ``o``, with the angle factor of
    ``form`` (``angle_factors``)."""
    picks = [
        choose(c.track.rows, c.track.resolution, o, pair_key, form)[0] for c in cases
    ]
    return score_picks(cases, picks, angle_bound)


def previous_rule(rows):
    """The rule of gates the cost replaced, on the same readings, for
    comparison: candidates with coverage at least 0.99, clipped share at most
    0.05, viewing angle at most 65° and cell deficit at most 0.3, the tests
    dropped in turn (the angle, then the cells, then coverage and clipping)
    where no view passes, a view at 90° or more never a candidate; then the
    candidates within 0.15 of the best candidate's pair ZNCC; then the
    smallest semi-major axis, a tie to the smaller semi-minor axis and then
    the earlier view."""
    usable = [
        i
        for i, v in enumerate(rows)
        if v["coverage"] is not None
        and not (_angle(v) is not None and _angle(v) >= 90.0)
    ]

    def passes(v, dropped):
        tests = []
        if dropped < 3:
            tests += [
                v["coverage"] >= 0.99,
                v["clipped_share"] is None or v["clipped_share"] <= 0.05,
            ]
        if dropped < 2:
            tests.append(v["cell_deficit"] is None or v["cell_deficit"] <= 0.3)
        if dropped < 1:
            tests.append(_angle(v) is None or _angle(v) <= 65.0)
        return all(tests)

    candidates = []
    for dropped in range(4):
        candidates = [i for i in usable if passes(rows[i], dropped)]
        if candidates:
            break
    pairs = [
        rows[i]["pair_zncc"] for i in candidates if rows[i]["pair_zncc"] is not None
    ]
    if pairs:
        best = max(pairs)
        candidates = [
            i
            for i in candidates
            if rows[i]["pair_zncc"] is None or rows[i]["pair_zncc"] >= best - 0.15
        ]
    candidates = [i for i in candidates if rows[i]["semi_major"] is not None]
    if not candidates:
        return None

    def key(i):
        minor = rows[i]["semi_minor"]
        return (rows[i]["semi_major"], math.inf if minor is None else minor, i)

    return min(candidates, key=key)


def sweep_one(cases, o, field, angle_bound):
    """The counts at each swept value of ``field``, the others held at ``o``."""
    return [
        (v, score(cases, replace(o, **{field: v}), angle_bound)) for v in SWEEP[field]
    ]


def best_runs(results):
    """The runs of adjacent swept values tied at the best (lenient, exact),
    and the middle of the longest run, the lower middle of an even run."""
    key = [(s[1], s[0]) for _, s in results]
    best = max(key)
    runs, run = [], []
    for (v, _), k in zip(results, key):
        if k == best:
            run.append(v)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    longest = max(runs, key=len)
    return runs, longest[(len(longest) - 1) // 2]


def tune_options(tune, held, angle_bound, out):
    """Each parameter alone from the starting values: the candidate is the
    middle of the best tied run on the tuning half by (lenient, exact), or
    the starting value where it lies in a best run. A candidate is kept only
    where the held-out half confirms it, scoring at least as well on both
    counts and better on one; the kept candidates together are the chosen
    values."""
    chosen = {}
    for field in SWEEP:
        start = getattr(START, field)
        runs, candidate = best_runs(sweep_one(tune, START, field, angle_bound))
        if any(start in r for r in runs):
            out(f"  {field:20s} {start:g} is in a best run on the tuning half: kept")
            continue
        o = replace(START, **{field: candidate})
        t_start, t_cand = score(tune, START, angle_bound), score(tune, o, angle_bound)
        h_start, h_cand = score(held, START, angle_bound), score(held, o, angle_bound)
        confirmed = (
            h_cand[0] >= h_start[0]
            and h_cand[1] >= h_start[1]
            and h_cand[:2] != h_start[:2]
        )
        verdict = "confirmed" if confirmed else "not confirmed, kept"
        out(
            f"  {field:20s} {start:g} -> {candidate:g}: tuning {fmt(t_start)} -> {fmt(t_cand)},"
            f" held out {fmt(h_start)} -> {fmt(h_cand)}: {verdict}"
        )
        if confirmed:
            chosen[field] = candidate
    return replace(START, **chosen)


def fmt(s):
    """Exact / lenient / lenient within the angle bound, and the unreviewed
    count in brackets."""
    return f"{s[0]:2d} / {s[1]:2d} / {s[2]:2d} [{s[4]}]"


def changes_between(tracks, pick_a, pick_b, costs_b=None):
    """The tracks whose pick differs between two rules as ``(track, a, b)``,
    and a count of the term of ``costs_b`` (the second rule's costs) that
    most separates the first rule's pick from the second's."""
    changed, terms = [], Counter()
    for t in tracks:
        a, b = pick_a(t), pick_b(t)
        if a == b:
            continue
        changed.append((t, a, b))
        if costs_b is not None and a is not None and b is not None:
            costs = costs_b(t)
            if isinstance(costs[a], str):
                terms["excluded: " + costs[a]] += 1
            else:
                terms[costliest_term(costs[a], costs[b])] += 1
        else:
            terms["none"] += 1
    return changed, terms


def localization_error(t, row):
    """The mean error, px, of the views other than ``row`` aligned to its
    tile, or ``None`` where that alignment was not read."""
    image = str(t.rows[row]["image"])
    errors = (t.localized or {}).get(image)
    if errors is None:
        return None
    others = [e for k, e in errors.items() if k != image]
    return float(np.mean(others)) if others else None


def compare_localization(changed):
    """For tracks whose pick changes, the mean error of the views other than
    both picks, aligned to each pick's tile: two arrays, one per pick."""
    ea, eb = [], []
    for t, a, b in changed:
        if a is None or b is None or not t.localized:
            continue
        ia, ib = str(t.rows[a]["image"]), str(t.rows[b]["image"])
        la, lb = t.localized.get(ia), t.localized.get(ib)
        if la is None or lb is None:
            continue
        common = [k for k in la if k in lb and k not in (ia, ib)]
        if common:
            ea.append(float(np.mean([la[k] for k in common])))
            eb.append(float(np.mean([lb[k] for k in common])))
    return np.array(ea), np.array(eb)


def mean_error(gt, pick):
    """The mean and median, over the ground-truth tracks, of the other views'
    error aligned to ``pick``'s tile."""
    e = [localization_error(t, pick(t)) for t in gt if pick(t) is not None]
    e = [x for x in e if x is not None]
    return np.mean(e), np.median(e)


def gt_change(gt, pick_a, pick_b):
    """For the ground-truth tracks whose pick differs between two rules: the
    count, and the mean error of the views other than both picks aligned to
    each pick's tile."""
    ch, _ = changes_between(gt, pick_a, pick_b)
    ea, eb = compare_localization(ch)
    if not len(ea):
        return f"{len(ch):3d}"
    return f"{len(ch):3d} {ea.mean():.3f}->{eb.mean():.3f}"


def compare_forms(tracks, gt, tune, held, cases, bound, previous, out):
    """Section 4: each form of the angle factor swept, and its value chosen.

    A form's starting value is the swept value whose picks differ from the
    quadrature's at ``σ_n = 3`` on the fewest pool tracks, so the form changes
    the rule as little as it can. Its candidate is the middle of the run of
    values tied best on the tuning half, by lenient then exact count, kept
    only where the held-out half scores at least as well on both counts as
    the starting value and better on one."""

    def cached(form):
        picks = {}

        def pick(t):
            key = id(t)
            if key not in picks:
                picks[key] = choose(t.rows, t.resolution, START, form=form)[0]
            return picks[key]

        return pick

    def scores(pick, cs):
        return score_picks(cs, [pick(c.track) for c in cs], bound)

    quadrature = cached(QUADRATURE)
    out(
        "  Per value: hand picks exact / lenient / lenient within the bound on the"
        " tuning half | held out | all; the ground truths' mean error over every"
        " track; the pool picks that differ from the quadrature's (Q) and the"
        " previous rule's; the ground-truth picks that differ, with the other"
        " views' mean error aligned to the old pick and to the new; picks above 65°"
        " over the pool and the ground truths"
    )
    chosen = {}
    for name, values in FORMS.items():
        out(f"  {name}: {FORM_NAMES[name]}")
        pickers = {v: cached((name, v)) for v in values}
        for v in values:
            pick = pickers[v]
            above = sum(
                1
                for x in tracks + gt
                if pick(x) is not None and (_angle(x.rows[pick(x)]) or 0.0) > 65.0
            )
            out(
                f"    {v:<5g} {fmt(scores(pick, tune))} | {fmt(scores(pick, held))}"
                f" | {fmt(scores(pick, cases))} | gt {mean_error(gt, pick)[0]:.3f}"
                f" | pool vs Q {sum(pick(x) != quadrature(x) for x in tracks):3d}"
                f" vs previous {sum(pick(x) != previous(x) for x in tracks):3d}"
                f" | gt vs Q {gt_change(gt, quadrature, pick)}"
                f" vs previous {gt_change(gt, previous, pick)} | >65° {above}"
            )
        start = min(
            values, key=lambda v: sum(pickers[v](x) != quadrature(x) for x in tracks)
        )
        runs, candidate = best_runs([(v, scores(pickers[v], tune)) for v in values])
        if any(start in r for r in runs):
            out(f"    start {start:g} is in a best run on the tuning half: kept")
            chosen[name] = start
            continue
        hs, hc = scores(pickers[start], held), scores(pickers[candidate], held)
        confirmed = hc[0] >= hs[0] and hc[1] >= hs[1] and hc[:2] != hs[:2]
        out(
            f"    start {start:g}, candidate {candidate:g}: held out {fmt(hs)} -> {fmt(hc)}:"
            f" {'confirmed' if confirmed else 'not confirmed, start kept'}"
        )
        chosen[name] = candidate if confirmed else start
    out(f"  chosen: {chosen}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("directory")
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--seed", type=int, default=20261011)
    ap.add_argument("--angle-bound", type=float, default=10.0)
    ap.add_argument("--out", help="also write the report here")
    ap.add_argument(
        "--capped-radius-factor",
        type=float,
        default=None,
        help="the starting capped_radius_factor (default: the rule's)",
    )
    ap.add_argument(
        "--first-review",
        action="store_true",
        help="score against the first review's hand picks alone",
    )
    args = ap.parse_args()
    global START
    if args.capped_radius_factor is not None:
        START = replace(START, capped_radius_factor=args.capped_radius_factor)
    bound = args.angle_bound
    lines: list[str] = []
    # The report holds σ and °, which a Windows pipe's default code page
    # cannot encode.
    sys.stdout.reconfigure(encoding="utf-8")

    def out(s=""):
        print(s)
        lines.append(s)

    tracks, all_tracks, eligible = load(Path(args.directory))
    fill_blur_matched(tracks)
    out("1. The Python rule against the Rust rule at its defaults")
    every = tracks + all_tracks
    differ, costs_differ, worst, n_rows = check_against_rust(every)
    out(
        f"  {len(every)} tracks, {n_rows} rows: picks differ on {len(differ)} {differ[:5]},"
        f" costs or terms differ on {costs_differ} rows,"
        f" largest relative cost difference {worst:.1e}"
    )

    cases, skipped = hand_cases(tracks, args.cases, args.first_review)
    tune, held = split(cases, args.seed)
    out()
    review = "first review" if args.first_review else "second review"
    out(f"2. Hand-picked cases, scored against the {review}")
    out(f"  {len(cases)} cases scored; left out: {skipped}")
    out(f"  tuning {len(tune)}, held out {len(held)}")
    for ds in sorted({c.ds for c in cases}):
        n_tune = sum(c.ds == ds for c in tune)
        out(f"    {ds:12s} tuning {n_tune}, held out {sum(c.ds == ds for c in held)}")

    out()
    out(
        "3. Each parameter swept alone from the starting values"
        f" (exact / lenient / lenient within {bound:g}° [unreviewed])"
    )
    for field in SWEEP:
        out(f"  {field}")
        for v in SWEEP[field]:
            o = replace(START, **{field: v})
            mark = " *" if v == getattr(START, field) else ""
            out(
                f"    {v:<7g} tuning {fmt(score(tune, o, bound))}"
                f"   held out {fmt(score(held, o, bound))}"
                f"   all {fmt(score(cases, o, bound))}{mark}"
            )
    out()
    out("  Candidates on the tuning half, and the held-out half's check:")
    tuned = tune_options(tune, held, bound, out)
    changed = {
        f.name: (getattr(START, f.name), getattr(tuned, f.name))
        for f in dataclasses.fields(Options)
        if getattr(START, f.name) != getattr(tuned, f.name)
    }
    out(f"  chosen changes: {changed or 'none'}")

    weight0 = replace(START, angle_weight=0.0)
    settings = [
        ("starting values", START, None),
        ("angle_weight = 0", weight0, None),
        ("quadrature σ_n = 3", START, QUADRATURE),
        ("no step", replace(START, capped_radius_factor=1.0), None),
        ("agreement_band .075", replace(START, agreement_band=0.075), None),
    ]
    if tuned != START:
        settings.append(("chosen values", tuned, None))

    def rule(o, pair_key="pair_zncc", form=None):
        return lambda t: choose(t.rows, t.resolution, o, pair_key, form)[0]

    def previous(t):
        return previous_rule(t.rows)

    gt = [t for t in (all_tracks or tracks) if t.localized]
    out()
    out(
        "4. The angle factor's form, each swept with the other parameters at the"
        " starting values"
    )
    compare_forms(tracks, gt, tune, held, cases, bound, previous, out)

    pickers = [(label, rule(o, form=f)) for label, o, f in settings]
    pickers.append(("previous rule", previous))
    out()
    out(f"5. Counts, exact / lenient / lenient within {bound:g}° [unreviewed]")
    out(
        f"  {'':20s} tuning ({len(tune)})     held out ({len(held)})   all ({len(cases)})"
    )
    table = {}
    for label, pick in pickers:
        table[label] = [
            score_picks(cs, [pick(c.track) for c in cs], bound)
            for cs in (tune, held, cases)
        ]
        t, h, a = table[label]
        out(f"  {label:20s} {fmt(t)}    {fmt(h)}    {fmt(a)}")
    out(
        "  Two-sided lenient (both differences within the bounds), tuning / held out / all:"
    )
    for label, _ in pickers:
        t, h, a = table[label]
        out(f"  {label:20s} {t[3]:2d} / {h[3]:2d} / {a[3]:2d}")
    shown = [c for c in cases if c.shown]
    unshown = [c for c in cases if not c.shown]
    out(
        f"  The cases the second review showed ({len(shown)}) | did not show"
        f" ({len(unshown)}):"
    )
    for label, pick in pickers:
        s, u = (
            score_picks(cs, [pick(c.track) for c in cs], bound)
            for cs in (shown, unshown)
        )
        out(f"  {label:20s} {fmt(s)}    {fmt(u)}")

    out()
    out("6. The agreement penalty on blur-matched pair ZNCC")
    with_bm = [
        c for c in cases if any(x.get("bm_pair_zncc") is not None for x in c.track.rows)
    ]
    out(f"  {len(with_bm)} of {len(cases)} cases have blur-matched readings")
    rows = [x for c in cases for x in c.track.rows if x.get("bm_pair_zncc") is not None]
    moved = [x["bm_pair_zncc"] - x["py_pair_zncc"] for x in rows]
    moved = [d for d in moved if abs(d) > 1e-9]
    gap = [
        abs(x["py_pair_zncc"] - x["pair_zncc"])
        for x in rows
        if x["pair_zncc"] is not None
    ]
    out(
        f"  {len(rows)} rows: blur matching moves the pair ZNCC of {len(moved)}"
        f" (mean {np.mean(moved) if moved else 0:+.3f}); the tiles' plain pair ZNCC is"
        f" within {max(gap) if gap else 0:.1e} of the bench's"
    )
    for label, o, f in settings:
        plain = score(cases, o, bound, "pair_zncc", f)
        bm = score(cases, o, bound, "bm_or_plain", f)
        n = sum(
            rule(o, form=f)(c.track) != rule(o, "bm_or_plain", f)(c.track)
            for c in cases
        )
        out(
            f"  {label:20s} plain {fmt(plain)}   blur-matched {fmt(bm)}   picks that differ {n}"
        )
    pool_bm = [
        t for t in tracks if any(x.get("bm_pair_zncc") is not None for x in t.rows)
    ]
    n = sum(rule(tuned)(t) != rule(tuned, "bm_or_plain")(t) for t in pool_bm)
    out(f"  pool: blur matching changes the pick on {n} of {len(pool_bm)} tracks")
    for field in ("agreement_band", "agreement_scale"):
        res = [
            (v, score(tune, replace(tuned, **{field: v}), bound, "bm_or_plain"))
            for v in SWEEP[field]
        ]
        cells = "  ".join(f"{v:g}:{s[0]}/{s[1]}" for v, s in res)
        out(f"    tuning half, blur-matched, {field} (exact/lenient): {cells}")

    out()
    out("7. Pool: picks that change, and the term the old pick loses on")
    out(f"  {len(tracks)} tracks: the review cases and each dataset's sampled tracks")
    comparisons = [
        ("angle_weight = 0 -> starting", rule(weight0), rule(START), START),
        ("quadrature -> starting", rule(START, form=QUADRATURE), rule(START), START),
        ("previous rule -> starting", previous, rule(START), START),
    ]
    if tuned != START:
        comparisons.insert(0, ("starting -> chosen", rule(START), rule(tuned), tuned))
    for label, pa, pb, ob in comparisons:
        ch, terms = changes_between(
            tracks, pa, pb, lambda t, ob=ob: choose(t.rows, t.resolution, ob)[1]
        )
        by_ds = dict(Counter(t.ds for t, _, _ in ch))
        out(f"  {label}: {len(ch)} change; the old pick's costliest term {dict(terms)}")
        out(f"    by dataset {by_ds}")

    out()
    out(
        "8. Ground truths: the other views aligned to a pick's tile, error from the projection (px)"
    )
    out(f"  {len(gt)} ground-truth tracks of three or more views")
    for label, pa, pb, _ in comparisons:
        ch, _ = changes_between(gt, pa, pb)
        ea, eb = compare_localization(ch)
        if len(ea):
            d = eb - ea
            out(
                f"  {label}: {len(ch)} picks change; mean {ea.mean():.3f} -> {eb.mean():.3f}"
                f" ({d.mean():+.3f}, median {np.median(d):+.3f});"
                f" better on {(d < 0).sum()}, worse on {(d > 0).sum()}"
            )

    best = [
        min(
            e
            for e in (localization_error(t, i) for i in range(len(t.rows)))
            if e is not None
        )
        for t in gt
        if any(localization_error(t, i) is not None for i in range(len(t.rows)))
    ]
    out(
        f"  Mean over every track of the other views' error (the best view per track {np.mean(best):.3f}):"
    )
    for field in ("angle_weight", "agreement_band", "cell_deficit_band"):
        cells = [
            f"{v:g}:{mean_error(gt, rule(replace(tuned, **{field: v})))[0]:.3f}"
            for v in SWEEP[field]
        ]
        out(f"    {field}: " + "  ".join(cells))
    m = mean_error(gt, previous)
    out(f"    previous rule: {m[0]:.3f}")
    above = {}
    for label, pick in pickers:
        above[label] = sum(
            1
            for t in tracks + gt
            if pick(t) is not None and (_angle(t.rows[pick(t)]) or 0.0) > 65.0
        )
    out(
        f"  Picks above 65° over the pool and the ground truths ({len(tracks) + len(gt)} tracks): {above}"
    )

    out()
    out("9. What the readings exercise, over the pool")
    facts = Counter()
    for t in tracks:
        eligible_rows = [x for x in t.rows if x["rule"]["excluded_by"] is None]
        facts["tracks"] += 1
        if any(x["semi_major"] is None for x in eligible_rows):
            facts["an eligible view with no radius"] += 1
        if eligible_rows and all(x["semi_major"] is None for x in eligible_rows):
            facts["no eligible view with a radius"] += 1
        if any(
            START.min_coverage <= x["coverage"] < START.coverage_band
            for x in eligible_rows
        ):
            facts["an eligible view covering 0.9 to 0.99"] += 1
        if any((x["clipped_share"] or 0.0) > START.clipped_band for x in eligible_rows):
            facts["an eligible view clipped past 0.05"] += 1
        if any(x["rule"]["excluded_by"] == "back_facing" for x in t.rows):
            facts["a back-facing view"] += 1
        if any(x["rule"]["excluded_by"] == "coverage" for x in t.rows):
            facts["a view under the coverage floor"] += 1
    out(f"  {dict(facts)}")
    out("  Points with no eligible view (every stored reference cleared):")
    for e in eligible:
        out(f"    {e['ds']:12s} {e['no_eligible_view']:5d} of {e['with_two_views']:6d}")

    out()
    out("10. The step on a radius at the cap, capped_radius_factor")
    capped_radius_step(tracks, gt, cases, tune, held, bound, out)

    out()
    out("11. The cells the cell check judges")
    cell_exclusions(tracks, gt, cases, tune, held, bound, out)

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


STEP_VALUES = [1.0, 1.01, 1.05, 1.1, 1.25, 1.5, 1.75, 2.0, 2.05, 2.25, 2.5]


def capped_radius_step(tracks, gt, cases, tune, held, bound, out):
    """Section 10: what the step on a radius at the cap changes.

    Every other parameter is at its starting value. ``no step`` is the rule
    with ``capped_radius_factor = 1``. A pick flips from a capped view when
    the factor passes the lowest cost of an uncapped eligible view over the
    capped pick's cost without the step, since the step multiplies only the
    capped views' costs."""
    no_step = replace(START, capped_radius_factor=1.0)
    case_ids = {id(c.track): c.id for c in cases}
    facts = Counter()
    flips = []
    for t in tracks + gt:
        pick, costs = choose(t.rows, t.resolution, no_step)
        eligible = [i for i, c in enumerate(costs) if not isinstance(c, str)]
        if not eligible:
            continue
        pool = t in tracks
        capped = [i for i in eligible if _capped(t.rows[i])]
        key = "pool" if pool else "ground truths"
        facts[f"{key}: eligible rows"] += len(eligible)
        facts[f"{key}: eligible rows at the cap"] += len(capped)
        if capped and len(capped) == len(eligible):
            facts[f"{key}: tracks with every eligible row at the cap"] += 1
        uncapped = [i for i in eligible if i not in capped]
        if pick in capped and uncapped:
            facts[f"{key}: tracks picking a capped row over an uncapped one"] += 1
            best = min(uncapped, key=lambda i: costs[i]["cost"])
            flips.append(
                (
                    costs[best]["cost"] / costs[pick]["cost"],
                    t,
                    pick,
                    best,
                )
            )
    out(f"  {dict(facts)}")
    out("  Tracks picking a capped row over an uncapped one with no step:")
    for factor, t, pick, best in sorted(flips, key=lambda f: f[0]):
        a, b = t.rows[pick], t.rows[best]
        hand = next((c for c in cases if c.track is t), None)
        label = case_ids.get(id(t)) or f"{t.ds} {t.kind} {t.point}"
        hand_name = (
            "" if hand is None else f", hand pick {t.rows[hand.hand]['image_name']}"
        )
        out(
            f"    {label}: flips above {factor:.3f}; capped {a['image_name']}"
            f" -> {b['image_name']} (r {b['semi_major']:.3f},"
            f" pair ZNCC {a['pair_zncc'] or float('nan'):.3f} -> {b['pair_zncc'] or float('nan'):.3f},"
            f" cell deficit {a['cell_deficit'] or 0:.3f} -> {b['cell_deficit'] or 0:.3f},"
            f" angle {_angle(a) or 0:.0f}° -> {_angle(b) or 0:.0f}°){hand_name}"
        )

    def picker(o):
        return lambda t: choose(t.rows, t.resolution, o)[0]

    base = picker(no_step)
    out(
        "  Per factor: hand picks exact / lenient / lenient within the bound,"
        " tuning | held out | all; pool picks changed from no step; ground-truth"
        " picks changed, the other views' mean error aligned to the no-step pick"
        " and to this one, better / worse"
    )
    for f in STEP_VALUES:
        o = replace(START, capped_radius_factor=f)
        pick = picker(o)
        hand = [
            score_picks(cs, [pick(c.track) for c in cs], bound)
            for cs in (tune, held, cases)
        ]
        pool_changed = [t for t in tracks if pick(t) != base(t)]
        ch, _ = changes_between(gt, base, pick)
        ea, eb = compare_localization(ch)
        gt_cell = f"{len(ch)}"
        if len(ea):
            d = eb - ea
            gt_cell += (
                f": {ea.mean():.3f} -> {eb.mean():.3f},"
                f" {(d < 0).sum()} / {(d > 0).sum()}"
            )
        mark = " *" if f == START.capped_radius_factor else ""
        out(
            f"    {f:<5g} {fmt(hand[0])} | {fmt(hand[1])} | {fmt(hand[2])}"
            f" | pool {len(pool_changed):2d}"
            f" {sorted(case_ids.get(id(t)) or f'{t.ds}:{t.point}' for t in pool_changed)}"
            f" | gt {gt_cell}{mark}"
        )


# The floor on the typical agreement, ``REFERENCE_MIN_JUDGED_CELL_ZNCC``, and
# the cap of the cells' self-similarity reading.
MIN_JUDGED_CELL_ZNCC = 0.5
CELL_CAP = 3.0
# The forms of the cell check compared (``cell_exclusions``): for each, which
# of a view's own cells count in the typical agreement and which are judged,
# from the cell's semi-axes ``[major, minor]`` and the count of its samples off
# the photograph. "both (this build)" is ``cell_agreement``'s.


def _every(axes, off):
    return True


def _on_photo(axes, off):
    return off == 0


def _textured(axes, off):
    return not axes[1] >= CELL_CAP


def _both(axes, off):
    return off == 0 and not axes[1] >= CELL_CAP


CELL_RULES = {
    "every cell (before)": (_every, _every),
    "texture only": (_every, _textured),
    "on the photograph only": (_on_photo, _on_photo),
    "both (this build)": (_on_photo, _both),
    "both, no texture also out of the typical": (_both, _both),
}


def _cell_readings(t):
    """A track's per-cell readings: ``(k, 3, 3)`` pair ZNCC grid, ``(k, 3, 3,
    2)`` semi-axes and ``(k, 3, 3)`` off-photograph counts, ``None`` where a
    row lacks one (a reading taken before ``measure.py`` recorded them)."""
    if any(x.get("pair_zncc_grid") is None for x in t.rows):
        return None
    nan = float("nan")
    grid = np.array(
        [
            [[nan if v is None else v for v in r] for r in x["pair_zncc_grid"]]
            for x in t.rows
        ],
        float,
    )
    axes = np.array(
        [
            [[[nan if v is None else v for v in c] for c in r] for r in x["cell_axes"]]
            if x.get("cell_axes")
            else np.full((3, 3, 2), nan)
            for x in t.rows
        ],
        float,
    )
    off = np.array([x.get("cell_off_photo") or [[0] * 3] * 3 for x in t.rows], float)
    return grid, axes, off


def _own_cells(readings, test):
    """Per view and cell, ``test`` of the cell's semi-axes and off-photograph
    count, as a ``(k, 3, 3)`` bool array."""
    _, axes, off = readings
    return np.array(
        [
            [
                [bool(test(axes[v, i, j], off[v, i, j])) for j in range(3)]
                for i in range(3)
            ]
            for v in range(len(axes))
        ]
    )


def cell_deficits(readings, rule):
    """The cell check over one track's readings with ``rule``, a pair of tests
    saying which of each view's own cells count in the typical agreement and
    which may be judged: ``(deficits, typical, judged)``, as
    ``cell_agreement_from_pairs`` computes them. The typical agreement is the
    median over the views counted in the cell; a view's deficit is the
    largest shortfall over the cells it is judged in, ``0`` with none and
    ``None`` with no reading in any."""
    grid = readings[0]
    k = len(grid)
    counted = _own_cells(readings, rule[0])
    readable = _own_cells(readings, rule[1])
    typical = np.full((3, 3), np.nan)
    for i in range(3):
        for j in range(3):
            z = grid[counted[:, i, j], i, j]
            z = z[np.isfinite(z)]
            if len(z):
                typical[i, j] = np.median(z)
    with np.errstate(invalid="ignore"):
        judged = readable & (typical >= MIN_JUDGED_CELL_ZNCC)[None]
    deficits = []
    for v in range(k):
        if not judged[v].any():
            deficits.append(0.0)
            continue
        d = (typical - grid[v])[judged[v]]
        d = d[np.isfinite(d)]
        deficits.append(float(d.max()) if len(d) else None)
    return deficits, typical, judged


def _with_deficits(t, deficits):
    """``t`` with each row's ``cell_deficit`` replaced."""
    rows = [dict(x, cell_deficit=d) for x, d in zip(t.rows, deficits)]
    return dataclasses.replace(t, rows=rows)


def cell_exclusions(tracks, gt, cases, tune, held, bound, out):
    """Section 11: the view-cells the cell check leaves out, and what that
    changes, from the per-cell readings ``measure.py`` records."""
    every = [t for t in tracks + gt if _cell_readings(t) is not None]
    if not every:
        out("  no track carries per-cell readings")
        return
    readings = {id(t): _cell_readings(t) for t in every}
    computed = {
        name: {id(t): cell_deficits(readings[id(t)], rule) for t in every}
        for name, rule in CELL_RULES.items()
    }
    this = computed["both (this build)"]
    mismatch = sum(
        1
        for t in every
        for x, d in zip(t.rows, this[id(t)][0])
        if (x["cell_deficit"] is None) != (d is None)
        or (d is not None and abs(x["cell_deficit"] - d) > 1e-9)
    )
    uncounted = sum(1 for t in every for x in t.rows if x.get("cell_off_photo") is None)
    out(
        f"  {len(every)} tracks; the recomputed cell deficits with both exclusions"
        f" differ from the bench's on {mismatch} rows; {uncounted} rows carry no"
        " off-photograph counts (a patch at infinity, whose tiles measure.py does"
        " not render) and count as on the photograph"
    )
    # This build's picks read the bench's own cell deficits, which also see
    # the samples off the photograph of a tile measure.py did not render.
    for t in every:
        _, typical, judged = this[id(t)]
        this[id(t)] = ([x["cell_deficit"] for x in t.rows], typical, judged)
    before = computed["every cell (before)"]
    pool_ids = {id(t) for t in tracks}
    out(
        "  View-cells: all; judged before (typical agreement at the floor);"
        " not judged by the rule's own-cell test, of them judged before and over"
        " the band before; cell deficits changed; changed across the band"
    )
    for name in list(CELL_RULES)[1:]:
        for label, sel in (("pool", pool_ids), ("ground truths", None)):
            ts = [t for t in every if (id(t) in pool_ids) == (sel is not None)]
            n = judged_before = left = left_judged = left_over = changed = crossed = 0
            for t in ts:
                grid = readings[id(t)][0]
                d0, typ0, judged0 = before[id(t)]
                d1, _, judged1 = computed[name][id(t)]
                readable = _own_cells(readings[id(t)], CELL_RULES[name][1])
                with np.errstate(invalid="ignore"):
                    over = judged0 & ((typ0[None] - grid) > START.cell_deficit_band)
                n += grid.size
                judged_before += int(judged0.sum())
                left += int((~readable).sum())
                left_judged += int((~readable & judged0).sum())
                left_over += int((~readable & over).sum())
                for a, b in zip(d0, d1):
                    a = 0.0 if a is None else a
                    b = 0.0 if b is None else b
                    if abs(a - b) > 1e-9:
                        changed += 1
                        if (a > START.cell_deficit_band) != (
                            b > START.cell_deficit_band
                        ):
                            crossed += 1
            out(
                f"    {name:42s} {label:13s} {n:6d} {judged_before:6d} {left:5d}"
                f" ({left_judged} judged, {left_over} over the band)"
                f" deficits changed {changed}, across the band {crossed}"
            )

    def picker(name):
        return lambda t: choose(
            _with_deficits(t, computed[name][id(t)][0]).rows, t.resolution, START
        )[0]

    def score_cases(name, cs):
        pick = picker(name)
        return score_picks(cs, [pick(c.track) for c in cs], bound)

    out(
        "  Per rule: hand picks exact / lenient / lenient within the bound,"
        " tuning | held out | all; pool picks changed from before; ground-truth"
        " picks changed, the other views' mean error aligned to the pick before"
        " and to this one, better / worse"
    )
    pool = [t for t in tracks if id(t) in readings]
    gts = [t for t in gt if id(t) in readings]
    base = picker("every cell (before)")
    for name in CELL_RULES:
        pick = picker(name)
        hand = [score_cases(name, cs) for cs in (tune, held, cases)]
        changed = [t for t in pool if pick(t) != base(t)]
        ch, _ = changes_between(gts, base, pick)
        ea, eb = compare_localization(ch)
        gt_cell = f"{len(ch)}"
        if len(ea):
            d = eb - ea
            gt_cell += (
                f": {ea.mean():.3f} -> {eb.mean():.3f}, {(d < 0).sum()} / {(d > 0).sum()},"
                f" median {np.median(d):+.3f}"
            )
        case_ids = {id(c.track): c.id for c in cases}
        out(
            f"    {name:42s} {fmt(hand[0])} | {fmt(hand[1])} | {fmt(hand[2])}"
            f" | pool {len(changed):2d}"
            f" {sorted(case_ids.get(id(t)) or f'{t.ds}:{t.point}' for t in changed)}"
            f" | gt {gt_cell}"
        )
    pick = picker("both (this build)")
    for t in pool + gts:
        if pick(t) == base(t):
            continue
        a, b = t.rows[base(t)], t.rows[pick(t)]
        label = next(
            (c.id for c in cases if c.track is t), f"{t.ds} {t.kind} {t.point}"
        )
        out(
            f"      {label}: {a['image_name']} (cell deficit before"
            f" {before[id(t)][0][base(t)] or 0:.3f}, now {this[id(t)][0][base(t)] or 0:.3f})"
            f" -> {b['image_name']} (before {before[id(t)][0][pick(t)] or 0:.3f},"
            f" now {this[id(t)][0][pick(t)] or 0:.3f})"
        )

    survey_cells(tracks, readings, before, this, out)


def survey_cells(tracks, readings, before, this, out):
    """The cells of the maintainer's survey (``cell_survey.json``), found by
    their track and image, by the cause named: how many the check still
    judges, how many each exclusion leaves out, and the cell's deficit
    (typical minus own) before and now."""
    if not SURVEY.exists():
        return
    survey = json.loads(SURVEY.read_text(encoding="utf-8"))
    by_track = {}
    for s in survey["tracks"]:
        t = next(
            (
                t
                for t in tracks
                if id(t) in readings
                and (
                    t.case == s["case"]
                    if s["case"]
                    else (t.ds, t.point, t.case) == (s["dataset"], s["point"], None)
                )
            ),
            None,
        )
        by_track[s["id"]] = t
    out(
        f"  The survey's {len(survey['cells'])} cells (deficit 0.25 or more when"
        " surveyed), by the cause named: cells; found; judged now; left out for"
        " no texture; for samples off the photograph; over the band before -> now"
    )
    groups = {}
    for c in survey["cells"]:
        groups.setdefault(c["causes"][0], []).append(c)
    detail = []
    for cause, cells in sorted(groups.items(), key=lambda g: -len(g[1])):
        found = judged = no_tex = off_photo = over0 = over1 = 0
        for c in cells:
            t = by_track.get(c["track"])
            if t is None:
                continue
            names = [x["image_name"] for x in t.rows]
            if c["image"] not in names:
                continue
            v = names.index(c["image"])
            i, j = divmod(c["cell"], 3)
            grid, axes, off = readings[id(t)]
            found += 1
            d0 = before[id(t)][1][i, j] - grid[v, i, j]
            judged0 = before[id(t)][2][v, i, j]
            d1 = this[id(t)][1][i, j] - grid[v, i, j]
            judged1 = this[id(t)][2][v, i, j]
            judged += bool(judged1)
            no_tex += bool(axes[v, i, j, 1] >= CELL_CAP)
            off_photo += bool(off[v, i, j] > 0)
            band = START.cell_deficit_band
            over0 += bool(judged0 and d0 > band)
            over1 += bool(judged1 and d1 > band)
            detail.append(
                f"    {cause:9s} {c['track']} {c['image']} cell {c['cell']}:"
                f" surveyed {c['deficit']:.3f}, before {d0:.3f}, now "
                + (f"{d1:.3f}" if judged1 else "not judged")
                + f" (axes {axes[v, i, j, 0]:.2f}, {axes[v, i, j, 1]:.2f};"
                f" {int(off[v, i, j])} off the photograph)"
            )
        out(
            f"    {cause:9s} {len(cells):2d} {found:2d} {judged:2d} {no_tex:2d}"
            f" {off_photo:2d}  {over0:2d} -> {over1:2d}"
        )
    for line in detail:
        out(line)


def fill_blur_matched(tracks):
    """Give every row ``bm_or_plain``: its blur-matched pair ZNCC where it
    has one and its plain pair ZNCC where not (a patch at infinity, whose
    tiles ``measure.py`` does not render)."""
    for t in tracks:
        for x in t.rows:
            bm = x.get("bm_pair_zncc")
            x["bm_or_plain"] = bm if bm is not None else x["pair_zncc"]


if __name__ == "__main__":
    sys.exit(main())
