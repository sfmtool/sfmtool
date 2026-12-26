# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`SfmrReconstruction.clear_inconsistent_colour` and
`clear_inconsistent_colour_refusal`, on the demo scene's photographs, its
colour model calibrated once for the module. What the step flags and writes
is tested in Rust (`crates/sfmtool-core/src/reconstruction/
inconsistent_colour/tests.rs`); these tests check that the binding reaches
it, with its options, its progress and its errors, and that its report says
what the returned reconstruction holds. See
`specs/core/reconstruction/clear-inconsistent-colour.md` and
`specs/python-bindings.md` § "Clearing inconsistent colour".
"""

import cv2
import numpy as np
import pytest

from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import DemoScene, SfmrReconstruction

from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

# The settings under which the demo scene's five cameras, far apart, give
# near-identical pairs: each view pairs with the view nearest it, whatever
# the angle and the scale.
WIDE = {"pair_max_angle_deg": 180.0, "pair_max_scale_ratio": 1e6, "min_null_pairs": 1}

# The defaults the docstring states, which a call with none given must take.
DEFAULTS = {
    "texel_quantile": 0.9973,
    "view_quantile": 0.99,
    "max_flagged_share_surface": 0.33,
    "max_flagged_share_flat": 0.5,
    "min_null_pairs": 100,
    "pair_max_angle_deg": 5.0,
    "pair_max_scale_ratio": 1.15,
    "sampler": "per_view",
    "view_direction_term": True,
}

# The report's per-observation, per-image, per-point and per-change arrays,
# with their dtypes.
OBSERVATION_COLUMNS = {
    "observation_decisions": np.uint8,
    "observation_not_judged_reasons": np.uint8,
    "observation_read_texels": np.uint32,
    "observation_flagged_texels": np.uint32,
    "observation_directions": np.uint8,
}
IMAGE_COLUMNS = {
    "image_judged": np.uint32,
    "image_clean": np.uint32,
    "image_kept_whole": np.uint32,
    "image_retired": np.uint32,
    "image_flagged": np.uint32,
    "image_read_texels": np.uint64,
    "image_flagged_texels": np.uint64,
    "image_flagged_share_of_judged": np.float32,
}
POINT_COLUMNS = {
    "point_measured": np.bool_,
    "point_observations_before": np.uint32,
    "point_observations_after": np.uint32,
    "point_judged": np.uint32,
    "point_flagged": np.uint32,
    "point_retired": np.uint32,
    "point_reference_flagged": np.bool_,
    "point_dropped": np.bool_,
}
CHANGE_COLUMNS = {
    "reference_change_points": np.uint32,
    "reference_change_from_images": np.uint32,
    "reference_change_from_flagged_shares": np.float32,
    "reference_change_to_images": np.int64,
    "reference_change_outcomes": np.uint8,
}
COUNT_KEYS = {
    "judged",
    "clean",
    "kept_whole",
    "retired",
    "flagged",
    "not_judged",
    "not_judged_total",
    "read_texels",
    "flagged_texels",
    "brighter",
    "darker",
    "chroma",
}


@pytest.fixture(scope="module")
def scene():
    return DemoScene.render()


@pytest.fixture(scope="module")
def images(scene):
    return list(scene.photographs)


@pytest.fixture(scope="module")
def recon(scene):
    return scene.reconstruction()


@pytest.fixture(scope="module")
def calibrated(recon, images):
    out, report = recon.calibrate_colour_model(images)
    assert report["calibrated_image_count"] == 5
    return out


@pytest.fixture(scope="module")
def cleared(calibrated, images):
    """The step at its defaults on the calibrated demo reconstruction, and
    the events its progress received."""
    events = []
    out, report = calibrated.clear_inconsistent_colour(
        images, progress=Progress(on_event=events.append)
    )
    return out, report, events


def painted(images, image, x, y, size, value):
    """``images`` with a square of side ``size`` from ``(x, y)`` of photograph
    ``image`` set to the grey ``value``."""
    out = [np.array(i) for i in images]
    out[image][max(y, 0) : y + size, max(x, 0) : x + size] = value
    return out


def a_view(recon):
    """The row, point and image of a view of the first point with five views
    that is not that point's reference view, and the whole pixel under its
    keypoint."""
    counts = np.asarray(recon.observation_counts)
    point = int(np.flatnonzero(counts == 5)[0])
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    reference = starts[point] + int(recon.reference_observations[point])
    row = next(r for r in range(starts[point], starts[point + 1]) if r != reference)
    image = int(recon.track_image_indexes[row])
    x, y = (int(v) for v in recon.keypoints_xy[row])
    return row, point, image, x, y


def test_the_report_holds_every_view_image_and_point(calibrated, cleared, images):
    out, report, events = cleared
    observations = calibrated.observation_count
    for name, dtype in OBSERVATION_COLUMNS.items():
        assert report[name].shape == (observations,), name
        assert report[name].dtype == dtype, name
    for name, dtype in IMAGE_COLUMNS.items():
        assert report[name].shape == (5,), name
        assert report[name].dtype == dtype, name
    assert report["image_not_judged"].shape == (5, 6)
    for name, dtype in POINT_COLUMNS.items():
        assert report[name].shape == (calibrated.point_count,), name
        assert report[name].dtype == dtype, name
    changes = len(report["reference_change_points"])
    for name, dtype in CHANGE_COLUMNS.items():
        assert report[name].shape == (changes,), name
        assert report[name].dtype == dtype, name
    assert report["noise_floors_levels"].shape == (3, 2)
    assert report["noise_floors_levels"].dtype == np.float32
    # The legends.
    assert report["decision_names"] == [
        "clean",
        "kept_whole",
        "retired",
        "not_judged",
    ]
    assert report["not_judged_reason_names"] == [
        "image_not_calibrated",
        "no_photograph",
        "no_patch",
        "point_constrained",
        "too_few_calibrated_views",
        "no_texel_read",
    ]
    assert report["direction_names"] == ["brighter", "darker", "chroma"]
    assert report["reference_outcome_names"] == [
        "replaced_by_unflagged",
        "replaced_by_least_flagged",
        "replaced_by_not_judged",
        "kept",
        "no_reference",
    ]
    for group in ("counts", "flat", "surface"):
        assert set(report[group]) == COUNT_KEYS, group
        assert list(report[group]["not_judged"]) == report["not_judged_reason_names"]
    # The counts are the observation columns summed: every view is in one
    # decision, a judged view has no not-judged reason, and a view has a
    # direction where it has a flagged texel.
    decisions = report["observation_decisions"]
    reasons = report["observation_not_judged_reasons"]
    counts = report["counts"]
    for code, name in enumerate(report["decision_names"][:3]):
        assert (decisions == code).sum() == counts[name], name
    not_judged = decisions == 3
    assert not_judged.sum() == counts["not_judged_total"]
    assert (reasons[~not_judged] == 255).all()
    for code, name in enumerate(report["not_judged_reason_names"]):
        assert (reasons == code).sum() == counts["not_judged"][name], name
    flagged = report["observation_flagged_texels"] > 0
    assert flagged.sum() == counts["flagged"]
    assert ((report["observation_directions"] != 255) == flagged).all()
    assert report["observation_read_texels"].sum() == counts["read_texels"]
    assert report["image_judged"].sum() == counts["judged"]
    assert report["image_flagged"].sum() == counts["flagged"]
    # The demo scene holds no patch surface: every view is of a flat point.
    assert report["flat"]["judged"] == counts["judged"] > 0
    assert report["surface"]["judged"] == 0
    assert not report["point_measured"].any()
    # Its five cameras are far apart, so at the default pair limits it has
    # fewer near-identical pairs than the hundred the bars need, and they are
    # read from every view.
    assert report["null"] == "all_views"
    assert report["null_pair_count"] < 100
    assert np.isfinite(report["bar"]) and report["bar"] > 0
    assert report["min_region_texels"] >= 1
    # The calibration stored the colour test at these defaults, so the step
    # judges by it and reads none: the bar and the minimum region are the
    # stored ones, and no phase reads them.
    test = calibrated.colour_model["calibration"]["colour_test"]
    assert np.float32(report["bar"]) == np.float32(test["bar"])
    assert report["min_region_texels"] == test["min_region_texels"]
    assert report["null_view_count"] == test["null_view_count"]
    # The phases of the run, in order.
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    order = [
        "read noise floors",
        "read null views",
        "judge views",
        "choose references",
        "write back",
    ]
    assert [p for p in entered if p in order] == order[2:]
    # With no test stored the step reads it, in two phases of its own, and
    # reads the one the calibration stored.
    model = dict(calibrated.colour_model)
    model["calibration"] = {**model["calibration"], "colour_test": None}
    bare = calibrated.clone_with_changes(colour_model=model)
    events = []
    _, read = bare.clear_inconsistent_colour(
        images, progress=Progress(on_event=events.append)
    )
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert [p for p in entered if p in order] == order
    assert np.float32(read["bar"]) == np.float32(report["bar"])
    assert read["min_region_texels"] == report["min_region_texels"]
    np.testing.assert_array_equal(
        read["noise_floors_levels"], report["noise_floors_levels"]
    )


def test_the_report_hands_out_read_only_arrays(cleared):
    _, report, _ = cleared
    for name in (
        *OBSERVATION_COLUMNS,
        *IMAGE_COLUMNS,
        *POINT_COLUMNS,
        "image_not_judged",
        "noise_floors_levels",
    ):
        with pytest.raises(ValueError, match="read-only"):
            report[name][0] = 0


def test_the_defaults_are_the_stated_ones(calibrated, images, cleared):
    _, report, _ = cleared
    _, stated = calibrated.clear_inconsistent_colour(images, **DEFAULTS)
    for key in ("bar", "min_region_texels", "null", "null_pair_count"):
        assert stated[key] == report[key], key
    for name in OBSERVATION_COLUMNS:
        assert (stated[name] == report[name]).all(), name


def test_the_options_reach_the_step(calibrated, images, cleared):
    _, report, _ = cleared
    # Pairs of any angle and scale: the bars are read from the pairs.
    _, wide = calibrated.clear_inconsistent_colour(images, **WIDE)
    assert wide["null"] == "near_identical_pairs"
    assert wide["null_pair_count"] > report["null_pair_count"]
    assert wide["null_view_count"] >= 1
    # A lower texel quantile gives a lower bar.
    _, low = calibrated.clear_inconsistent_colour(images, texel_quantile=0.9)
    assert low["bar"] < report["bar"]
    # The report states the view-direction term only where it is on, as by
    # default. The scene has five views of a point, too few for the figures of
    # the terms to be read from, so its calibration stores no term.
    _, off = calibrated.clear_inconsistent_colour(images, view_direction_term=False)
    assert off["view_direction_term"] is None
    assert set(report["view_direction_term"]) == {
        "point_count",
        "coefficient_spread_stops",
        "leftover_common_stops",
    }
    assert report["view_direction_term"]["point_count"] == 0


def test_the_view_direction_term_is_used_at_points_with_four_views_or_more():
    # Photographs in memory, so that nothing is written beside them.
    recon = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    photographs = [
        cv2.cvtColor(cv2.imread(str(SEOUL_BULL_DIR / name)), cv2.COLOR_BGR2RGB)
        for name in recon.image_names
    ]
    recon, calibration = recon.calibrate_colour_model(photographs)
    _, off = recon.clear_inconsistent_colour(photographs, view_direction_term=False)
    _, on = recon.clear_inconsistent_colour(photographs, view_direction_term=True)
    term = on["view_direction_term"]
    # Compared through a term are the points the calibration gave one, under
    # the figures it stored.
    figures = calibration["view_direction_term"]
    fitted = recon.point_view_direction_status == 1
    assert term["point_count"] == fitted.sum() == figures["point_count"] > 20
    assert figures["min_views"] == 4
    judged = on["point_judged"]
    # A point at infinity is seen from one direction and has none.
    finite = recon.positions_xyzw[:, 3] != 0
    np.testing.assert_array_equal(fitted, finite & (judged >= 4))
    assert (judged[finite] == 3).any() and (judged[finite] == 4).any()
    assert term["coefficient_spread_stops"] == pytest.approx(
        figures["coefficient_spread_stops"], rel=1e-6
    )
    # The term leaves a part of the leftover the views are judged with.
    whole = calibration["held_out_leftover_common_stops"]
    assert 0 < term["leftover_common_stops"] < 0.95 * whole
    # It changes what the views are found to be, and not which are judged.
    assert (on["point_judged"] == off["point_judged"]).all()
    assert (on["observation_flagged_texels"] != off["observation_flagged_texels"]).any()
    # The calibration reads the test it stores through the terms, and the step
    # at its defaults judges by it.
    test = recon.colour_model["calibration"]["colour_test"]
    assert test["options"]["view_direction_term"] is True
    events = []
    _, default = recon.clear_inconsistent_colour(
        photographs, progress=Progress(on_event=events.append)
    )
    assert np.float32(default["bar"]) == np.float32(test["bar"])
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert "judge views" in entered and "read null views" not in entered
    assert default["view_direction_term"] == term


def test_options_out_of_range_are_refused(calibrated, images):
    for options, match in (
        ({"texel_quantile": 1.0}, "texel_quantile"),
        ({"view_quantile": 0.0}, "view_quantile"),
        ({"max_flagged_share_surface": 1.5}, "max_flagged_share_surface"),
        ({"max_flagged_share_flat": -0.1}, "max_flagged_share_flat"),
        ({"pair_max_angle_deg": 0.0}, "pair_max_angle_deg"),
        ({"pair_max_scale_ratio": 0.5}, "pair_max_scale_ratio"),
        ({"sampler": "nearest"}, "unknown sampler"),
    ):
        with pytest.raises(ValueError, match=match):
            calibrated.clear_inconsistent_colour(images, **options)
        # Refused before the images are looked at.
        with pytest.raises(ValueError, match=match):
            calibrated.clear_inconsistent_colour(object(), **options)
    with pytest.raises(OverflowError):
        calibrated.clear_inconsistent_colour(images, min_null_pairs=-1)
    with pytest.raises(ValueError, match="5 views, got 4"):
        calibrated.clear_inconsistent_colour(images[:4])


def test_a_colour_model_with_no_calibrated_image_is_refused(recon, calibrated, images):
    refusal = recon.clear_inconsistent_colour_refusal
    assert "no calibrated image" in refusal
    assert calibrated.clear_inconsistent_colour_refusal is None
    with pytest.raises(ValueError) as raised:
        recon.clear_inconsistent_colour(images)
    assert str(raised.value) == refusal
    # Refused before the images are looked at.
    with pytest.raises(ValueError, match="no calibrated image"):
        recon.clear_inconsistent_colour(object())


def test_a_cancelled_progress_raises_interrupted_error(calibrated, images):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        calibrated.clear_inconsistent_colour(images, progress=progress)


def test_a_covered_view_is_retired_and_the_result_differs_only_there(
    calibrated, images
):
    row, point, image, x, y = a_view(calibrated)
    covered = painted(images, image, x - 20, y - 20, 40, 235)
    out, report = calibrated.clear_inconsistent_colour(covered, **WIDE)
    decisions = report["observation_decisions"]
    assert decisions[row] == 2, report["observation_flagged_texels"][row]  # retired
    assert report["observation_directions"][row] == 0  # brighter
    assert report["point_retired"][point] >= 1
    assert report["changed"]
    # Every retired view, and nothing else, is gone from the tracks, and the
    # points dropped are the ones the report names.
    retired = decisions == 2
    dropped = report["dropped_points"]
    assert out.observation_count == calibrated.observation_count - retired.sum()
    assert out.point_count == calibrated.point_count - len(dropped)
    assert report["point_dropped"].sum() == len(dropped)
    kept_points = np.flatnonzero(~report["point_dropped"])
    points = np.asarray(calibrated.track_point_indexes)
    kept_views = ~retired & np.isin(points, kept_points)
    assert (
        np.asarray(out.track_image_indexes)
        == np.asarray(calibrated.track_image_indexes)[kept_views]
    ).all()
    assert (
        np.asarray(out.observation_counts)
        == report["point_observations_after"][kept_points]
    ).all()
    assert (
        np.asarray(out.positions_xyzw)
        == np.asarray(calibrated.positions_xyzw)[kept_points]
    ).all()
    # Without the cover the view is kept.
    _, clean = calibrated.clear_inconsistent_colour(images, **WIDE)
    assert clean["observation_decisions"][row] != 2


def test_a_flagged_view_of_a_measured_point_keeps_its_observation_and_bits(
    calibrated, images
):
    surfaces = calibrated.to_patch_surfaces()
    status = np.ones(surfaces.point_count, np.uint8)  # measured
    measured = surfaces.clone_with_changes(
        patch_height_codes_y_x=np.array(surfaces.patch_height_codes_y_x),
        patch_visibility_y_x_bits=np.array(surfaces.patch_visibility_y_x_bits),
        patch_surface_status=status,
    )
    row, point, image, x, y = a_view(measured)
    block = painted(images, image, x - 1, y - 1, 12, 20)
    out, report = measured.clear_inconsistent_colour(block, **WIDE)
    assert report["point_measured"].all()
    assert report["surface"]["judged"] == report["counts"]["judged"]
    assert report["observation_decisions"][row] == 1  # kept_whole
    assert report["observation_directions"][row] == 1  # darker
    flagged = int(report["observation_flagged_texels"][row])
    assert 0 < flagged < report["observation_read_texels"][row]
    # Every observation kept holds the visibility row it held, the flagged
    # view's among them.
    decisions = report["observation_decisions"]
    kept = ~np.isin(
        np.asarray(measured.track_point_indexes), report["dropped_points"]
    ) & (decisions != 2)
    assert kept[row]
    assert (
        np.asarray(out.patch_visibility_y_x_bits)
        == np.asarray(measured.patch_visibility_y_x_bits)[kept]
    ).all()


def test_the_left_out_views_reach_the_step_and_are_checked(calibrated, images):
    row, point, image, x, y = a_view(calibrated)
    covered = painted(images, image, x - 20, y - 20, 40, 235)
    _, unset = calibrated.clear_inconsistent_colour(covered)
    flags = np.zeros(calibrated.observation_count, dtype=bool)
    _, none = calibrated.clear_inconsistent_colour(covered, left_out_views=flags)
    for name in OBSERVATION_COLUMNS:
        assert (none[name] == unset[name]).all(), name
    # A left-out view is judged and found to differ, and with only one view of
    # the point left in, that one has nothing to be judged against.
    points = calibrated.track_point_indexes
    flags[row] = True
    _, one = calibrated.clear_inconsistent_colour(covered, left_out_views=flags)
    assert one["observation_flagged_texels"][row] > 0
    assert one["point_judged"][point] == 5
    kept = np.flatnonzero((points == point) & ~flags)[0]
    flags[points == point] = True
    flags[kept] = False
    _, four = calibrated.clear_inconsistent_colour(covered, left_out_views=flags)
    reasons = four["not_judged_reason_names"]
    assert (
        reasons[four["observation_not_judged_reasons"][kept]]
        == "too_few_calibrated_views"
    )
    assert four["point_judged"][point] == 4
    with pytest.raises(ValueError, match="left-out"):
        calibrated.clear_inconsistent_colour(images, left_out_views=flags[:-1])
    with pytest.raises(TypeError):
        calibrated.clear_inconsistent_colour(
            images, left_out_views=flags.astype(np.uint8)
        )
