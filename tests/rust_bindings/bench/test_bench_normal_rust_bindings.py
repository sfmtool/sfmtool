# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bindings of the bench's normal steps.

``grown_plane_normal``, ``pairwise_flow_normal`` and ``masked_plane_normal``
are proved in Rust on synthetic planes; what is checked here is that each
binding hands back a new track and a report that carries the step's numbers in
the documented words, and that the settings reach the step. One test runs the
grown plane normal on a ground-truth point whose repeated passes did not settle
before the working grid was laid at each stage's plane.
"""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.bench import (
    Bench,
    commit,
    create_cluster,
    create_track,
    fit,
    grown_plane_normal,
    masked_plane_normal,
    pairwise_flow_normal,
)
from sfmtool.fileio import read_image_rgb
from sfmtool.patches import ImagePyramidSet
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    TEST_DATA_DIR,
    refine_all_normals,
)


@pytest.fixture(scope="module")
def embedded(seoul_bull_workspace_once):
    """The 17-image reconstruction, converted to ``embedded_patches``."""
    recon = SfmrReconstruction.load(seoul_bull_workspace_once)
    return recon.to_embedded_patches(normal="mean_viewing", extent_value=5.0)


@pytest.fixture(scope="module")
def edited(embedded):
    return EditedReconstruction(embedded)


@pytest.fixture(scope="module")
def images(embedded):
    workspace = Path(embedded.workspace_dir)
    return [read_image_rgb(workspace / name) for name in embedded.image_names]


@pytest.fixture(scope="module")
def fitted(embedded, edited, images):
    """The fixture's longest track, fitted, as the normal steps start from."""
    counts = np.asarray(embedded.observation_counts)
    if counts.size == 0 or counts.max() < 3:
        pytest.skip("the fixture holds no track of three observations")
    _, track = create_track(Bench(), edited, int(np.argmax(counts)))
    track, _ = fit(track, edited, images)
    return track


def _normal(track):
    patch_frame = track.patch_frame
    cross = np.cross(patch_frame["u_halfvec"], patch_frame["v_halfvec"])
    return cross / np.linalg.norm(cross)


def _keypoints(track):
    """Each observation's keypoint, ``None`` where it has none."""
    return [
        None
        if not o.get("track") or "keypoint" not in o["track"]
        else o["track"]["keypoint"].tolist()
        for o in track.observations
    ]


def _check_common(report, before, after):
    assert set(report) == {
        "normal",
        "estimate",
        "tilt",
        "evaluate",
        "surface_discarded",
        "text",
    }
    # The value holds no patch surface, so there is none to discard.
    assert report["surface_discarded"] is False
    np.testing.assert_allclose(report["normal"], _normal(after), atol=1e-9)
    np.testing.assert_allclose(report["tilt"]["normal"], report["normal"])
    assert report["evaluate"]["stage"] == "track"
    assert isinstance(report["text"], str) and report["text"]
    # A normal step turns the patch about its centre.
    np.testing.assert_allclose(
        before.patch_frame["center"], after.patch_frame["center"]
    )


GROWN_VIEW_KEYS = {
    "reference": {"kind"},
    "joined": {"kind", "shift", "grid_zncc", "distance", "held_zncc"},
    "shift_only": {"kind", "shift", "grid_zncc"},
    "left_out": {"kind", "reason", "distance", "held_zncc"},
    "not_attempted": {"kind"},
}
GROWN_REFUSALS = {
    "under_floor",
    "stopped_early",
    "too_far",
    "held_under_floor",
    "no_keypoint",
}

# The keys of each whole-grid round of a growth or a pair.
GRID_ROUND_KEYS = {"cap_deg", "turn_deg", "zncc"}

# The least side of the working grid, the width of the first window.
SPOT_WINDOW = 7
# The first turn cap of a whole-grid round, and the most a window stage turns.
STAGE_TURN_CAP_DEG = 12.0
MAX_GRID_ROUNDS = 16


@pytest.fixture(scope="module")
def grown(fitted, edited, images):
    """``grown_plane_normal`` at its defaults from the fitted track."""
    return grown_plane_normal(fitted, edited, images)


class TestGrownPlaneNormal:
    def test_the_report_carries_the_sequence(self, fitted, grown):
        turned, report = grown
        _check_common(report, fitted, turned)
        # The step writes no keypoint, whether or not it turned the patch.
        assert _keypoints(turned) == _keypoints(fitted)
        seq = report["estimate"]
        assert seq["kind"] == "grown_plane"
        assert isinstance(seq["reference"], int)
        assert seq["working_resolution"] >= SPOT_WINDOW
        widths = seq["window_half_widths"]
        assert widths == sorted(widths) and widths[0] == 3
        # The last window, half the side rounded, covers the whole grid.
        assert widths[-1] == int(np.floor(seq["working_resolution"] / 2 + 0.5))

        views = seq["views"]
        assert len(views) == fitted.observation_count
        for view in views:
            assert set(view) == GROWN_VIEW_KEYS[view["kind"]]
        assert views[seq["reference"]]["kind"] == "reference"
        assert sum(v["kind"] == "reference" for v in views) == 1
        joined = [v for v in views if v["kind"] == "joined"]
        assert seq["joined"] == len(joined)
        assert seq["left_out"] == sum(v["kind"] == "left_out" for v in views)
        assert seq["shift_only"] == sum(v["kind"] == "shift_only" for v in views)
        tried = {e["observation"] for e in seq["trace"]}
        tried |= {e["partner"]["observation"] for e in seq["trace"] if e["partner"]}
        assert seq["matched"] == len(tried)
        # The agreement is the mean score of the views in the plane.
        scores = [
            v["grid_zncc"]
            for v in views
            if v["kind"] in ("joined", "shift_only") and v["grid_zncc"] is not None
        ]
        if scores:
            assert seq["agreement"] == pytest.approx(np.mean(scores))
        else:
            assert seq["agreement"] is None
        # Every view grown against the reference was picked, and every view
        # picked was grown.
        assert {p["observation"] for p in seq["picks"]} == tried
        for view in joined:
            assert view["shift"].shape == (2,)
            assert isinstance(view["grid_zncc"], float)
        for view in views:
            if view["kind"] == "left_out":
                assert view["reason"] in GROWN_REFUSALS

        assert seq["trace"]
        for entry in seq["trace"]:
            assert set(entry) == {
                "observation",
                "image",
                "angle_deg",
                "partner",
                "attempts",
                "outcome",
                "combined_normal",
                "combined_sigma_deg",
            }
            assert entry["outcome"] in {"matched", "left_out"}
            # From the combined plane, then, on the second rung where that
            # is refused, from the starting plane; both at the
            # keypoint-implied shift, with no search.
            assert 1 <= len(entry["attempts"]) <= 2
            for attempt in entry["attempts"]:
                # One score per stage, None where a stage read none.
                assert isinstance(attempt["stage_zncc"], list)
                assert all(
                    z is None or isinstance(z, float) for z in attempt["stage_zncc"]
                )
                assert attempt["shift"].shape == (2,)
                assert np.linalg.norm(attempt["normal"]) == pytest.approx(1.0)
                assert attempt["refusal"] in {
                    None,
                    "under_floor",
                    "stopped_early",
                    "too_far",
                }
                assert attempt["tilt_start"] in {"starting", "combined"}
                # A joint growth's attempts carry its partner's shift.
                joint = entry["partner"] is not None
                assert (attempt["partner_shift"] is not None) == joint
                if attempt["view_zncc"] is not None:
                    assert joint and attempt["view_zncc"].shape == (2,)
                # Each view's distance from the plane kept before a joint
                # growth whose views reached the floor; too far refuses it.
                if attempt["view_distance"] is not None:
                    assert attempt["view_zncc"] is not None
                    assert attempt["view_distance"].shape == (2,)
                    # A distance that is not a number counts as too far.
                    far = bool(np.any(~(attempt["view_distance"] <= 3.0)))
                    assert far == (attempt["refusal"] == "too_far")
                else:
                    assert attempt["refusal"] != "too_far"
                stopped = attempt["refusal"] == "stopped_early"
                assert attempt["stage_turn_deg"].dtype == np.float64
                # One turn per fitted window stage, as far as the growth ran.
                assert len(attempt["stage_turn_deg"]) == len(attempt["stage_zncc"]) - (
                    1 if stopped else 2
                )
                # The stored patch axes are orthogonal to about 1e-8, so a turn
                # on the disc's edge reads its cap to about 1e-7.
                assert all(
                    t <= STAGE_TURN_CAP_DEG + 1e-6 for t in attempt["stage_turn_deg"]
                )
                assert len(attempt["grid_rounds"]) <= MAX_GRID_ROUNDS
                if not stopped:
                    assert attempt["grid_rounds"][0]["cap_deg"] == STAGE_TURN_CAP_DEG
                assert (stopped) == (not attempt["grid_rounds"])
                # A growth stopped early read no whole-grid score and no σ.
                if stopped:
                    assert attempt["grid_zncc"] is None
                    assert attempt["sigma_deg"] is None
                for r in attempt["grid_rounds"]:
                    assert set(r) == GRID_ROUND_KEYS
                    assert r["turn_deg"] <= r["cap_deg"] + 1e-6
                if not stopped:
                    assert (
                        attempt["grid_rounds"][-1]["zncc"] == attempt["stage_zncc"][-1]
                    )
            if entry["combined_normal"] is not None:
                assert np.linalg.norm(entry["combined_normal"]) == pytest.approx(1.0)

        for pick in seq["picks"]:
            assert set(pick) == {
                "observation",
                "image",
                "angle_deg",
                "offset_direction",
                "scale_px",
                "predicted_weak",
                "matched",
                "rung",
                "partner",
                "sigma_after_deg",
            }
            assert isinstance(pick["rung"], int)
            assert pick["offset_direction"].shape == (2,)
            assert isinstance(pick["matched"], bool)
            # A pick not matched has no σ after it.
            if not pick["matched"]:
                assert pick["sigma_after_deg"] is None
        assert seq["pairs_kept"] == sum(p["kept"] for p in seq["pairs"])
        for pair in seq["pairs"]:
            assert set(pair) == {
                "observations",
                "images",
                "angle_deg",
                "normal",
                "relative_shift",
                "zncc",
                "sigma_deg",
                "distance",
                "kept",
                "refusal",
                "grid_rounds",
            }
            assert pair["grid_rounds"]
            for r in pair["grid_rounds"]:
                assert set(r) == GRID_ROUND_KEYS
            assert len(pair["observations"]) == 2
            assert pair["relative_shift"].shape == (2,)
            assert np.linalg.norm(pair["normal"]) == pytest.approx(1.0)
            assert pair["kept"] == (pair["refusal"] is None)
            assert pair["refusal"] is None or pair["refusal"] in GROWN_REFUSALS | {
                "view_left_out"
            }

        assert seq["outcome"] in {"turned", "none_joined", "weak_turn"}
        assert seq["turned"] == (seq["outcome"] == "turned")
        assert (seq["outcome"] == "none_joined") == (seq["joined"] == 0)
        if seq["joined"] > 0:
            assert seq["turn_deg"] >= 0.0
            assert seq["turn_sigma_ratio"] == pytest.approx(
                seq["turn_deg"] / seq["precision"]["sigma_weak_deg"]
            )
        else:
            assert seq["turn_deg"] is None and seq["turn_sigma_ratio"] is None
        if seq["turned"]:
            np.testing.assert_allclose(report["normal"], seq["normal"], atol=1e-9)
            assert seq["turn_deg"] == pytest.approx(report["tilt"]["degrees"])
            precision = seq["precision"]
            assert set(precision) == {
                "sigma_weak_deg",
                "sigma_strong_deg",
                "discounted_sigma_weak_deg",
                "discounted_sigma_strong_deg",
                "low_confidence",
            }
            assert precision["sigma_weak_deg"] >= precision["sigma_strong_deg"]
            assert (
                precision["discounted_sigma_weak_deg"]
                >= precision["sigma_weak_deg"] - 1e-12
            )
            assert isinstance(precision["low_confidence"], bool)
        else:
            assert seq["normal"] is None and seq["precision"] is None
            np.testing.assert_allclose(_normal(turned), _normal(fitted), atol=1e-9)

    def test_the_default_is_the_rust_steps(self, fitted, edited, images, grown):
        _, plain = grown
        _, report = grown_plane_normal(fitted, edited, images, resolution=24)
        assert report["text"] == plain["text"]
        np.testing.assert_array_equal(report["normal"], plain["normal"])

    def test_the_selection_picks_near_to_far(self, grown):
        _, report = grown
        seq = report["estimate"]
        picks = seq["picks"]
        assert picks
        assert picks[0]["rung"] == 0
        rungs = [p["rung"] for p in picks]
        assert rungs == sorted(rungs)
        # Every try after the first that passed grows from the combined
        # plane first; the first rung's tries from the starting plane. A
        # joint growth's try is its pick's, and its partner is a pick of the
        # same rung.
        by_observation = {p["observation"]: p for p in picks}
        for entry in seq["trace"]:
            pick = by_observation[entry["observation"]]
            if entry["partner"] is not None:
                partner = by_observation[entry["partner"]["observation"]]
                assert partner["rung"] == pick["rung"]
                assert partner["partner"] == pick["observation"]
            first = entry["attempts"][0]["tilt_start"]
            assert first == ("starting" if pick["rung"] == 0 else "combined")
            starts = [a["tilt_start"] for a in entry["attempts"]]
            assert starts == sorted(starts, key=lambda s: s != "combined")
            # Past the second rung, a pick is grown from the combined plane
            # alone.
            if pick["rung"] >= 2:
                assert starts == ["combined"]

    def test_a_large_turn_on_weak_evidence_keeps_the_start(self):
        """Point 180 of seoul_bull v01, seen in three images. The turn to the
        plane found is 79 degrees with a weakest sigma of 90 degrees: a turn
        over 70 degrees that is under three times its sigma, so the plane is
        reported and not turned to."""
        recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
        images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
        edited = EditedReconstruction(recon)
        _, track = create_track(Bench(), edited, WEAK_TURN_POINT)
        kept, report = grown_plane_normal(track, edited, images)
        seq = report["estimate"]
        assert seq["outcome"] == "weak_turn"
        assert not seq["turned"]
        assert report["tilt"]["degrees"] == 0.0
        np.testing.assert_allclose(_normal(kept), _normal(track), atol=1e-9)
        # The found plane, its turn and its precision are still reported.
        assert seq["turn_deg"] > 70.0
        assert seq["precision"]["sigma_weak_deg"] > seq["turn_deg"] / 3.0
        assert np.linalg.norm(seq["normal"]) == pytest.approx(1.0)
        assert not np.allclose(seq["normal"], report["normal"])
        assert seq["joined"] > 0
        assert _keypoints(kept) == _keypoints(track)
        assert "normal left unchanged: large turn on weak evidence" in report["text"]

    def test_resolution_is_the_r_the_working_grid_follows(
        self, fitted, edited, images, grown
    ):
        # The fixture stores no patch bitmaps, so ``resolution`` is the ``R``
        # the working grid's side is clamped to ``R ..= 2R`` by, and the side
        # is never under the first window's 7. The default ``R`` is 24.
        _, default = grown
        assert 24 <= default["estimate"]["working_resolution"] <= 48
        _, report = grown_plane_normal(fitted, edited, images, resolution=4)
        assert 7 <= report["estimate"]["working_resolution"] <= 8
        _, report = grown_plane_normal(fitted, edited, images, resolution=40)
        assert 40 <= report["estimate"]["working_resolution"] <= 80

    def test_bad_settings_are_refused(self, fitted, edited, images):
        # Past 1024, up to a size that would overflow, refused rather than
        # allocated.
        for value in [1, 1025, 2**31]:
            with pytest.raises(ValueError, match="resolution"):
                grown_plane_normal(fitted, edited, images, resolution=value)

    def test_a_constant_of_the_step_is_not_a_keyword(self, fitted, edited, images):
        for name in [
            "weak_turn_deg",
            "working_resolution",
            "fit",
        ]:
            with pytest.raises(TypeError, match=name):
                grown_plane_normal(fitted, edited, images, **{name: 1.0})

    def test_a_cluster_is_refused(self, edited, images):
        _, track = create_cluster(Bench(), 4, "IMG_0042", (142.0, 197.5), radius_px=7.5)
        with pytest.raises(ValueError, match="cluster"):
            grown_plane_normal(track, edited, images)

    def test_a_detailed_progress_records_the_phases_and_changes_nothing(
        self, fitted, edited, images, grown
    ):
        plain_track, plain = grown
        progress = Progress(detailed=True)
        turned, report = grown_plane_normal(fitted, edited, images, progress=progress)
        collected = progress.collected().phases()
        # The call ends with what its reads of the photographs cost, at the
        # top, after the step's own phases: the reads by how each reached its
        # pixels, and no row of the cache, which decoded images are not read
        # through.
        reads_at = next(
            k
            for k, phase in enumerate(collected)
            if (phase.name, phase.depth) == ("photograph reads", 0)
        )
        phases, totals = collected[:reads_at], collected[reads_at:]
        assert [p.name for p in totals if p.depth == 0] == ["photograph reads"]
        inside = [p for p in totals if p.depth == 1]
        assert {p.name for p in inside} <= {
            "reused regions",
            "assembled regions",
            "tile path",
        }
        counted = sum(int(p.note.split(" ")[0]) for p in inside)
        assert totals[0].note == f"{counted} reads" and counted > 0
        # The report never carries the phases; the `Progress` holds them.
        assert "phases" not in report and "phases" not in plain
        _assert_same(report, plain)
        np.testing.assert_array_equal(_normal(turned), _normal(plain_track))
        # The keypoints the step wrote are the same too.
        _assert_same(
            [o["track"] for o in turned.observations],
            [o["track"] for o in plain_track.observations],
        )

        assert phases
        for phase in phases:
            assert phase.duration_s >= 0.0 and phase.start_s >= 0.0
            assert isinstance(phase.depth, int)
            for level, _ in phase.messages:
                assert level in {"info", "warn"}
        names = [phase.name for phase in phases]
        assert names[0] == "grown plane normal"
        assert phases[0].depth == 0
        # In entry order: each phase follows the phase it is inside, and
        # starts no earlier.
        for k, phase in enumerate(phases[1:], start=1):
            parent = next(p for p in reversed(phases[:k]) if p.depth + 1 == phase.depth)
            assert parent.start_s <= phase.start_s
        seq = report["estimate"]
        assert names.count("grown plane view") == len(seq["trace"])
        growths = sum(len(entry["attempts"]) for entry in seq["trace"])
        assert names.count("judge") == growths
        # One whole-grid stage per round of every growth.
        rounds = sum(
            len(a["grid_rounds"]) for entry in seq["trace"] for a in entry["attempts"]
        )
        assert names.count("whole-grid stage") == rounds >= growths
        assert names.count("window stage") == growths * (
            len(seq["window_half_widths"]) - 1
        )
        assert names.count("joint fit") == 0
        assert names.count("mean") >= (1 if seq["matched"] else 0)
        assert names.count("pair fit") == len(seq["pairs"])
        # One selection per pick grown alone and per joint growth, whose two
        # views are both picks.
        joint_picks = sum(p["partner"] is not None for p in seq["picks"])

        assert names.count("selection") == len(seq["picks"]) - joint_picks // 2
        assert names.count("shift-only fit") == seq["shift_only"]
        for once in ("setup", "turn"):
            assert names.count(once) == 1
        # Every phase lies within the step's.
        step = phases[0]
        end = step.start_s + step.duration_s
        for phase in phases[1:]:
            assert phase.depth >= 1
            assert phase.start_s + phase.duration_s <= end + 1e-3


def _assert_same(a, b):
    """``a`` and ``b`` are equal, arrays element by element and ``NaN`` equal."""
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            _assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b)
    else:
        assert a == b


# The rounds the step runs at most, the radii it fits each pair at, the most
# pairs it reads, and the largest sigma of a determined fit.
PAIRWISE_ROUNDS = 3
PAIRWISE_RADII = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
PAIRWISE_MAX_PAIRS = 10
PAIRWISE_MAX_SIGMA_DEG = 10.0

PAIRWISE_OUTCOMES = {"turned", "single_pair", "undetermined", "unstable"}
PAIRWISE_CROP_KEYS = {
    "rendered": {"kind", "image", "angle_deg", "samples_per_pixel", "coverage"},
    "too_oblique": {"kind", "image", "angle_deg"},
    "not_attempted": {"kind"},
}
PAIRWISE_FIT_KEYS = {
    "normal",
    "sigma_deg",
    "sigma_texture_deg",
    "sigma_residual_deg",
    "offset",
    "rms_residual",
    "residual_variance",
    "determined",
    "combined",
}


# A point of seoul_bull v02 seen in 7 images, which the step turns in three
# rounds of 10 pairs (2.5 degrees, at 3 half-extents), in well under a second.
PAIRWISE_POINT = 2

# The point of seoul_bull v01 whose Grown Plane turn is a weak one, and points
# of v02 whose pairwise-flow normal is undetermined and unstable. Each keeps its
# outcome when the keypoints move by a hundredth of a pixel, so the rounding of
# another platform does not change it.
WEAK_TURN_POINT = 180
UNDETERMINED_POINT = 84
UNSTABLE_POINT = 110


@pytest.fixture(scope="module")
def ground_truth():
    """seoul_bull v02 as an ``EditedReconstruction``, with its photographs."""
    path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    recon = SfmrReconstruction.load(str(path))
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    return EditedReconstruction(recon), images


@pytest.fixture(scope="module")
def flow_track(ground_truth):
    """The track of ``PAIRWISE_POINT``, as put on the bench."""
    edited, _ = ground_truth
    _, track = create_track(Bench(), edited, PAIRWISE_POINT)
    return track


@pytest.fixture(scope="module")
def pairwise(flow_track, ground_truth):
    """``pairwise_flow_normal`` at its defaults from ``flow_track``."""
    edited, images = ground_truth
    return pairwise_flow_normal(flow_track, edited, images)


def _check_round(round_, track):
    """One round's dict holds the step's numbers in the documented shape, and
    its per-radius counts agree with its pairs' fits."""
    radii, max_sigma_deg = PAIRWISE_RADII, PAIRWISE_MAX_SIGMA_DEG
    assert np.linalg.norm(round_["plane_normal"]) == pytest.approx(1.0)
    crops = round_["crops"]
    assert len(crops) == track.observation_count
    for crop in crops:
        assert set(crop) == PAIRWISE_CROP_KEYS[crop["kind"]]
    rendered = {k for k, c in enumerate(crops) if c["kind"] == "rendered"}
    assert len(rendered) >= 2
    assert round_["crop_half_width"] > 0
    assert round_["sample_spacing"] > 0.0
    assert [row["radius"] for row in round_["radii"]] == radii
    assert round_["pairs"]
    for pair in round_["pairs"]:
        a, b = pair["observations"]
        assert a < b and {a, b} <= rendered
        assert pair["images"] == [crops[a]["image"], crops[b]["image"]]
        assert pair["half_width"] > 0
        assert len(pair["fits"]) == len(radii)
        for fit_ in pair["fits"]:
            if fit_ is None:
                continue
            assert set(fit_) == PAIRWISE_FIT_KEYS
            assert fit_["normal"].shape == (3,) and fit_["offset"].shape == (2,)
            assert fit_["sigma_deg"] == max(
                fit_["sigma_texture_deg"], fit_["sigma_residual_deg"]
            )
            assert fit_["determined"] == (fit_["sigma_deg"] <= max_sigma_deg)
            assert fit_["determined"] or not fit_["combined"]
    for k, row in enumerate(round_["radii"]):
        fits = [p["fits"][k] for p in round_["pairs"] if p["fits"][k] is not None]
        assert row["pairs_fitted"] == len(fits)
        assert row["pairs_determined"] == sum(f["determined"] for f in fits)
        assert row["pairs_combined"] == sum(f["combined"] for f in fits)
        assert (row["normal"] is None) == (row["pairs_determined"] == 0)
    assert round_["outcome"] in PAIRWISE_OUTCOMES
    if round_["normal"] is not None:
        assert round_["chosen_radius"] in radii
        assert np.linalg.norm(round_["normal"]) == pytest.approx(1.0)


class TestPairwiseFlowNormal:
    def test_the_report_carries_every_round(self, flow_track, pairwise):
        turned, report = pairwise
        _check_common(report, flow_track, turned)
        assert _keypoints(turned) == _keypoints(flow_track)
        est = report["estimate"]
        assert set(est) == {
            "kind",
            "outcome",
            "chosen_radius",
            "normal",
            "sigma_deg",
            "turn_deg",
            "rounds",
        }
        assert est["kind"] == "pairwise_flow"
        rounds = est["rounds"]
        assert len(rounds) == PAIRWISE_ROUNDS
        for round_ in rounds:
            _check_round(round_, flow_track)
            assert len(round_["pairs"]) == PAIRWISE_MAX_PAIRS
            assert round_["samples_per_patch"] >= 24
        # Each round renders on the plane the round before handed on, and the
        # last hands on none.
        for before, after in zip(rounds, rounds[1:]):
            np.testing.assert_array_equal(before["next_plane"], after["plane_normal"])
        assert rounds[-1]["next_plane"] is None
        assert est["outcome"] == rounds[-1]["outcome"] == "turned"
        # The patch is turned to the last round's answer, facing as it did.
        np.testing.assert_allclose(report["normal"], est["normal"], atol=1e-9)
        assert np.dot(est["normal"], _normal(flow_track)) > 0.0
        assert est["chosen_radius"] == rounds[-1]["chosen_radius"]
        assert est["sigma_deg"] == rounds[-1]["sigma_deg"]
        assert est["turn_deg"] == pytest.approx(report["tilt"]["degrees"])

    def test_the_default_is_the_rust_steps_and_phases_change_nothing(
        self, flow_track, ground_truth, pairwise
    ):
        edited, images = ground_truth
        plain_track, plain = pairwise
        progress = Progress(detailed=True)
        turned, report = pairwise_flow_normal(
            flow_track, edited, images, resolution=24, progress=progress
        )
        phases = progress.collected().phases()
        assert "phases" not in report and "phases" not in plain
        _assert_same(report, plain)
        np.testing.assert_array_equal(_normal(turned), _normal(plain_track))
        names = [phase.name for phase in phases]
        assert names[0] == "pairwise flow normal"
        assert phases[0].depth == 0
        assert names.count("round") == PAIRWISE_ROUNDS
        assert names.count("crops") == PAIRWISE_ROUNDS

    def test_resolution_is_the_tile_the_closing_evaluation_reads(
        self, flow_track, ground_truth, pairwise
    ):
        """The step's normal does not depend on ``resolution``, which is the
        side of the tiles its closing evaluation reads the photographs at."""
        edited, images = ground_truth
        plain_track, plain = pairwise
        turned, report = pairwise_flow_normal(flow_track, edited, images, resolution=12)
        _assert_same(report["estimate"], plain["estimate"])
        np.testing.assert_array_equal(_normal(turned), _normal(plain_track))
        read, plain_read = (
            [o["track"]["pair_zncc"] for o in t.observations]
            for t in (turned, plain_track)
        )
        assert read != plain_read

    def test_an_undetermined_normal_is_reported_and_not_turned_to(self, ground_truth):
        """Point 84, seen in three images, of whose pairs no radius of the
        first round gives a determined fit, so that round is the last."""
        edited, images = ground_truth
        _, track = create_track(Bench(), edited, UNDETERMINED_POINT)
        turned, report = pairwise_flow_normal(track, edited, images)
        est = report["estimate"]
        assert est["outcome"] == "undetermined"
        assert est["rounds"][0]["pairs"]
        assert all(row["normal"] is None for row in est["rounds"][-1]["radii"])
        for key in ("chosen_radius", "normal", "sigma_deg", "turn_deg"):
            assert est[key] is None, key
        np.testing.assert_allclose(_normal(turned), _normal(track), atol=1e-9)

    def test_bad_settings_are_refused(self, flow_track, ground_truth):
        edited, images = ground_truth
        for value in [1, 1025, 2**31]:
            with pytest.raises(ValueError, match="resolution"):
                pairwise_flow_normal(flow_track, edited, images, resolution=value)

    def test_a_constant_of_the_step_is_not_a_keyword(self, flow_track, ground_truth):
        edited, images = ground_truth
        for name in ["rounds", "radii", "flow_patch_size", "fit"]:
            with pytest.raises(TypeError, match=name):
                pairwise_flow_normal(flow_track, edited, images, **{name: 1})

    def test_a_cluster_is_refused(self, ground_truth):
        edited, images = ground_truth
        _, track = create_cluster(Bench(), 4, "IMG_0042", (142.0, 197.5), radius_px=7.5)
        with pytest.raises(ValueError, match="cluster"):
            pairwise_flow_normal(track, edited, images)


MASKED_OUTCOMES = {
    "converged",
    "converged_reversal",
    "converged_read_back",
    "max_rounds",
    "too_few_cells",
    "no_reference",
}
SHARE_KEYS = {"member", "off", "no_height", "unknown", "mask"}


@pytest.fixture(scope="module")
def masked(flow_track, ground_truth):
    """``masked_plane_normal`` at its defaults from ``flow_track``."""
    edited, images = ground_truth
    return masked_plane_normal(flow_track, edited, images)


class TestMaskedPlaneNormal:
    def test_the_report_carries_both_stages(self, flow_track, ground_truth, masked):
        turned, report = masked
        _check_common(report, flow_track, turned)
        e = report["estimate"]
        assert e["kind"] == "masked_plane"
        assert e["start"] == "grown_plane"
        assert e["grown_plane"]["kind"] == "grown_plane"
        assert e["outcome"] in MASKED_OUTCOMES
        assert e["converged"] == e["outcome"].startswith("converged")
        assert e["rounds"] == len(e["steps_deg"])
        np.testing.assert_allclose(e["normal"], report["normal"], atol=1e-9)
        assert set(e["patch"]) == SHARE_KEYS and set(e["read"]) == SHARE_KEYS
        assert e["member_cells"] > 0 and e["renders"] > 0 and e["samples"] > 0
        assert e["warm_start"] == "not_given" and e["warm_start_reason"] is None
        state = e["state"]
        cells = state["cells_per_side"] ** 2
        assert len(state["classes"]) == cells
        assert state["heights"].shape == (cells,)
        assert state["selected"].dtype == bool and state["selected"].shape == (cells,)
        assert set(state["classes"]) <= {
            "member",
            "off",
            "no_height",
            "unknown",
            "unseen",
        }
        # The masked fit starts where Grown Plane Normal leaves the patch.
        edited, images = ground_truth
        progress = Progress()
        grown, _ = grown_plane_normal(flow_track, edited, images, progress=progress)
        np.testing.assert_allclose(e["start_normal"], _normal(grown), atol=1e-9)
        # Without detail the step's phases are recorded and its detail
        # phases, such as `setup` and `turn`, are not.
        names = [p.name for p in progress.collected().phases()]
        assert names[0] == "grown plane normal"
        assert "setup" not in names and "turn" not in names

    def test_the_masked_fit_alone_starts_from_the_given_normal(
        self, flow_track, ground_truth
    ):
        edited, images = ground_truth
        progress = Progress()
        _, report = masked_plane_normal(
            flow_track, edited, images, start="given", progress=progress
        )
        phases = progress.collected().phases()
        assert (phases[0].name, phases[0].depth) == ("masked plane normal", 0)
        e = report["estimate"]
        assert e["start"] == "given" and e["grown_plane"] is None
        np.testing.assert_allclose(e["start_normal"], _normal(flow_track), atol=1e-9)

    def test_a_state_returned_is_taken_back(self, ground_truth, masked):
        edited, images = ground_truth
        turned, report = masked
        state = report["estimate"]["state"]
        _, again = masked_plane_normal(
            turned, edited, images, start="given", warm_start=state
        )
        assert again["estimate"]["warm_start"] == "used"
        other = dict(state, half_extent=state["half_extent"] * 2.0)
        _, ignored = masked_plane_normal(
            turned, edited, images, start="given", warm_start=other
        )
        assert ignored["estimate"]["warm_start"] == "ignored"
        assert "half-extent" in ignored["estimate"]["warm_start_reason"]
        # A call that reads its cells with another setting does not continue.
        _, reread = masked_plane_normal(
            turned,
            edited,
            images,
            start="given",
            read_half_extents=2.5,
            warm_start=state,
        )
        assert reread["estimate"]["warm_start"] == "ignored"
        assert "other settings" in reread["estimate"]["warm_start_reason"]
        unread = {key: value for key, value in state.items() if key != "reading"}
        with pytest.raises(ValueError, match='no "reading"'):
            masked_plane_normal(turned, edited, images, warm_start=unread)
        with pytest.raises(ValueError, match="cell class"):
            masked_plane_normal(
                turned,
                edited,
                images,
                warm_start=dict(state, classes=["sideways"] * len(state["classes"])),
            )

    def test_bad_settings_are_refused(self, flow_track, ground_truth):
        edited, images = ground_truth
        for name, value in [
            ("cell_side", 7),
            ("cell_side", 26),
            ("resolution", 1),
            ("read_half_extents", 0.5),
            ("read_half_extents", float("nan")),
        ]:
            with pytest.raises(ValueError, match=name):
                masked_plane_normal(flow_track, edited, images, **{name: value})
        with pytest.raises(ValueError, match="start"):
            masked_plane_normal(flow_track, edited, images, start="sideways")

    def test_repeated_presses_with_the_state_returned_stay_put(self, ground_truth):
        """seoul_bull v02 point 37, seen by four views: each call after the
        first is handed the track and the per-cell state the call before
        returned, as Track View's presses are, and skips the Grown Plane
        stage, which from the masked fit's answer turns the patch away by
        some 15 degrees; the masked fit then stays within half a degree."""
        edited, images = ground_truth
        _, track = create_track(Bench(), edited, 37)
        track, report = masked_plane_normal(track, edited, images)
        assert report["estimate"]["grown_plane_skipped"] is None
        for press in range(2):
            state = report["estimate"]["state"]
            before = _normal(track)
            track, report = masked_plane_normal(track, edited, images, warm_start=state)
            e = report["estimate"]
            assert e["grown_plane_skipped"] == "per_cell_state"
            assert e["grown_plane"] is None
            assert e["warm_start"] == "used"
            turn = np.degrees(np.arccos(np.clip(before @ _normal(track), -1, 1)))
            assert turn < 0.5, f"press {press + 2} turned {turn:.2f} degrees"

    def test_a_cluster_is_refused(self, ground_truth):
        edited, images = ground_truth
        _, track = create_cluster(Bench(), 4, "IMG_0042", (142.0, 197.5), radius_px=7.5)
        with pytest.raises(ValueError, match="cluster"):
            masked_plane_normal(track, edited, images)

    def test_no_surface_is_measured_without_patch_surfaces(self, masked):
        turned, report = masked
        e = report["estimate"]
        assert e["surface"] is None and e["included_texels"] is None
        assert e["colour_test"] is None
        assert turned.patch_surface is None

    def test_a_point_is_read_by_colour_where_its_views_are_calibrated(
        self, ground_truth, masked
    ):
        """The ground truth's colour model calibrates no image, so the step
        reads the point by ZNCC and leaves no view out. Calibrated, the same
        point is read by ZNCC by default, and by colour with
        ``colour_reading=True``, when the report lists the views left out and
        those over the colour limit as observation indexes."""
        _, images = ground_truth
        e = masked[1]["estimate"]
        assert e["read_by_colour"] is False
        assert e["left_out"] == [] and e["over_colour_limit"] == []
        path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
        calibrated, _ = SfmrReconstruction.load(str(path)).calibrate_colour_model(
            images
        )
        edited = EditedReconstruction(calibrated)
        _, track = create_track(Bench(), edited, PAIRWISE_POINT)
        _, report = masked_plane_normal(track, edited, images)
        e = report["estimate"]
        assert e["read_by_colour"] is False
        assert e["left_out"] == [] and e["over_colour_limit"] == []
        turned, report = masked_plane_normal(track, edited, images, colour_reading=True)
        e = report["estimate"]
        assert e["read_by_colour"] is True
        observations = range(turned.observation_count)
        for key in ("left_out", "over_colour_limit"):
            assert all(isinstance(k, int) and k in observations for k in e[key])
        assert not set(e["left_out"]) & set(e["over_colour_limit"])
        assert e["reference"] not in e["left_out"]

    def test_the_bench_commits_the_surface_refine_all_normals_stores(
        self, ground_truth
    ):
        """Over the ground truth converted to patch surfaces, the track
        carries the point's unmeasured surface, the step measures one, and
        its commit stores exactly the rows the op ``refine_all_normals`` stores for the
        same point. Run again on the track it turned, which carries that
        measured surface, the step skips its Grown Plane stage for it."""
        _, images = ground_truth
        path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
        recon = SfmrReconstruction.load(str(path)).to_patch_surfaces()
        edited = EditedReconstruction(recon)
        _, track = create_track(Bench(), edited, PAIRWISE_POINT)
        before = track.patch_surface
        assert before["patch_surface_status"] == "unmeasured"
        assert np.all(before["patch_height_codes_y_x"] == 0)

        turned, report = masked_plane_normal(track, edited, images)
        e = report["estimate"]
        assert e["surface"] == "measured", e["surface"]
        # The ground truth's colour model calibrates no image, so the bits are
        # decided by cell shift and the report says no colour test applies.
        assert e["colour_test"] == "not_available"
        assert e["grown_plane_skipped"] is None and e["grown_plane"] is not None
        _, again = masked_plane_normal(turned, edited, images)
        assert again["estimate"]["grown_plane_skipped"] == "measured_surface"
        assert again["estimate"]["grown_plane"] is None
        surface = turned.patch_surface
        assert surface["patch_surface_status"] == "measured"
        codes = surface["patch_height_codes_y_x"]
        r = codes.shape[0]
        assert codes.dtype == np.int8 and codes.shape == (r, r)
        assert e["included_texels"] == int(np.count_nonzero(codes != -128))
        bits = surface["patch_visibility_y_x_bits"]
        assert bits.dtype == np.uint8
        assert bits.shape == (turned.observation_count, (r * r + 7) // 8)

        committed, done = commit(edited, turned)
        bench, forward, _ = committed.materialize()
        row = int(forward[done["point"]])
        run, run_report = refine_all_normals(
            recon, images, point_indexes=[PAIRWISE_POINT], normal="masked_plane_normal"
        )
        # The run reports the same answer for its colour test as the step.
        assert run_report["colour_test"] == "not_available"
        assert (
            bench.patch_surface_status[row] == run.patch_surface_status[PAIRWISE_POINT]
        )
        np.testing.assert_array_equal(
            bench.patch_height_codes_y_x[row],
            run.patch_height_codes_y_x[PAIRWISE_POINT],
        )
        np.testing.assert_array_equal(bench.patch_height_codes_y_x[row], codes)

        def observed(rec, point):
            first = np.searchsorted(rec.track_point_indexes, point)
            count = np.count_nonzero(rec.track_point_indexes == point)
            return rec.patch_visibility_y_x_bits[first : first + count]

        np.testing.assert_array_equal(
            observed(bench, row), observed(run, PAIRWISE_POINT)
        )

    def test_the_bench_commits_the_bitmap_and_readings_refine_all_normals_stores(
        self, ground_truth
    ):
        """With patch bitmaps, the commit stores the bitmap and readings its
        evaluation took through the measured surface: the bitmap and colour
        the op ``refine_all_normals`` stores for the same point byte for byte, and the
        readings to within float rounding (the bench adds the nine cells'
        sums for a tile's ellipse where a writer with the photographs reads
        the whole tile's). Its alpha is 0 exactly at the texels that are
        excluded or that the reference observation does not see. Point 197,
        whose measured surface leaves some texels out, so that the bitmap has
        texels without colour."""
        point = 197
        _, images = ground_truth
        path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
        recon = SfmrReconstruction.load(str(path))
        bitmaps, references = recon.patches.render_bitmaps(
            recon, ImagePyramidSet.read(recon)
        )
        recon = recon.clone_with_changes(
            patch_bitmaps=bitmaps, reference_observations=references
        ).to_patch_surfaces()
        edited = EditedReconstruction(recon)
        _, track = create_track(Bench(), edited, point)
        turned, report = masked_plane_normal(track, edited, images)
        assert report["estimate"]["surface"] == "measured"
        committed, done = commit(edited, turned)
        bench, forward, _ = committed.materialize()
        row = int(forward[done["point"]])
        run, _ = refine_all_normals(
            recon, images, point_indexes=[point], normal="masked_plane_normal"
        )
        bitmap = bench.patch_bitmaps[row]
        np.testing.assert_array_equal(bitmap, run.patch_bitmaps[point])
        np.testing.assert_array_equal(bench.colors[row], run.colors[point])

        def rows(rec, point):
            first = int(np.searchsorted(rec.track_point_indexes, point))
            count = int(np.count_nonzero(rec.track_point_indexes == point))
            return first, first + count

        b0, b1 = rows(bench, row)
        r0, r1 = rows(run, point)
        ours, theirs = bench.observation_readings, run.observation_readings
        for key, value in ours.items():
            if not isinstance(value, np.ndarray):
                continue
            np.testing.assert_allclose(
                value[b0:b1], theirs[key][r0:r1], rtol=1e-4, atol=1e-6, err_msg=key
            )
        codes = bench.patch_height_codes_y_x[row].ravel()
        reference = int(bench.reference_observations[row])
        bits = bench.patch_visibility_y_x_bits[b0 + reference]
        seen = np.unpackbits(bits, bitorder="little")[: codes.size].astype(bool)
        shown = (codes != -128) & seen
        np.testing.assert_array_equal(bitmap[..., 3].ravel() > 0, shown)
        assert not shown.all(), "the surface leaves some texel without colour"


def test_repeated_grown_plane_passes_stay_within_sigma_on_a_ground_truth_point():
    """seoul_bull v02 point 255 straddles a canopy edge, seen by three views
    within 4.1 degrees of each other, and its plane is poorly determined. The
    first pass from the stored normal turns it far (69.6 degrees measured;
    62.4 with the two-view ladder). Later passes do not settle: each turns it
    again by less than the weakest sigma it reports and by under 10 degrees
    (5.3 and 8.2 degrees against 21.0 and 18.1 measured; eight passes turn it 1.2 to 8.2 degrees
    after the first, at sigma 15 to 21), and every pass reports low
    confidence. With its two other views grown jointly the point is not one
    the step settles on, where the two-view ladder's later passes turned it
    0.1 to 4.4 degrees."""
    path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    recon = SfmrReconstruction.load(str(path))
    edited = EditedReconstruction(recon)
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    _, track = create_track(Bench(), edited, 255)
    passes = []
    for _ in range(3):
        track, report = grown_plane_normal(track, edited, images)
        estimate = report["estimate"]
        assert estimate["outcome"] == "turned"
        precision = estimate["precision"]
        assert precision["low_confidence"], precision
        passes.append((report["tilt"]["degrees"], precision["sigma_weak_deg"]))
    assert passes[0][0] > 30.0, passes
    for turn, sigma in passes[1:]:
        assert turn < sigma and turn < 10.0, passes


# A point of dino_dog_toy v01 seen in two images, images 61 and 65: the
# best-determined two-view point of the four test datasets (weakest sigma 1.6
# degrees, under the low-confidence bar of 3.67).
TWO_VIEW_POINT = 1000

# How far the normal may lie from the one recorded on Windows from the
# two-view ladder. The step's result depends on the platform's floating point
# where the score is flat in the tilt: on seoul_bull v02 point 192, whose
# weakest sigma is 33 degrees, macOS arm64 ended 0.55 degrees from Windows,
# about a sixtieth of that sigma, which here would be 0.03 degrees. The bound
# is five times that, and still fails on a change to how the one view is
# grown: with the grid laid once on the starting square the normal moves 0.18
# degrees, and with the windows at a fifth and a half of the grid 1.4 degrees.
TWO_VIEW_NORMAL_DEG = 0.15


@pytest.fixture(scope="module")
def dino_ground_truth():
    """dino_dog_toy v01 as an ``EditedReconstruction``, with its photographs."""
    directory = TEST_DATA_DIR / "images" / "dino_dog_toy"
    recon = SfmrReconstruction.load(
        str(directory / "dino_dog_toy_ground_truth_v01.sfmr")
    )
    images = [read_image_rgb(directory / name) for name in recon.image_names]
    return EditedReconstruction(recon), images


def test_grown_plane_on_two_views_grows_the_one_view_alone(dino_ground_truth):
    """A track of two views, the reference and one other, leaves the
    three-way ladder no partner: the one view is grown alone, with no joint
    growth in the trace or the picks, and the step gives the normal, ``σ``,
    outcome and low-confidence verdict the two-view ladder gave, recorded
    here from that step on Windows. On one platform the two-view result was
    measured bit-identical to the two-view ladder's on all 49 two-view points
    of the four test datasets; across platforms the result is not bit-stable,
    so this test bounds it: the normal and the turn within
    ``TWO_VIEW_NORMAL_DEG``, and the two ``σ`` within 5% (with the grid laid
    once they move 9%). The Rust test
    ``a_track_of_two_views_grows_its_one_view_alone`` checks the same
    structure on a synthetic scene."""
    edited, images = dino_ground_truth
    _, track = create_track(Bench(), edited, TWO_VIEW_POINT)
    assert sorted(o["image"] for o in track.observations) == [61, 65]
    turned, report = grown_plane_normal(track, edited, images)
    estimate = report["estimate"]
    assert estimate["outcome"] == "turned"
    [entry] = estimate["trace"]
    assert entry["partner"] is None
    assert all(
        a["partner_shift"] is None
        and a["view_zncc"] is None
        and a["view_distance"] is None
        for a in entry["attempts"]
    )
    [pick] = estimate["picks"]
    assert pick["partner"] is None and pick["matched"]
    assert estimate["matched"] == 1 and estimate["joined"] == 1
    recorded = np.array([0.37912708077215496, 0.7095127734425991, 0.5940153878031905])
    off = np.degrees(np.arccos(np.clip(abs(_normal(turned) @ recorded), -1.0, 1.0)))
    assert off < TWO_VIEW_NORMAL_DEG, off
    precision = estimate["precision"]
    assert precision["sigma_weak_deg"] == pytest.approx(1.5712386388812718, rel=0.05)
    assert precision["sigma_strong_deg"] == pytest.approx(1.2109071650131853, rel=0.05)
    # Under half the bar of 3.67 degrees, so the verdict does not flip with
    # the rounding the bounds above allow.
    assert not precision["low_confidence"]
    assert estimate["turn_deg"] == pytest.approx(
        2.161836667918495, abs=TWO_VIEW_NORMAL_DEG
    )
