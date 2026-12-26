# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The colour model operations of `SfmrReconstruction`: `calibrate_colour_model`,
`calibrate_uncalibrated_images` and `drop_colour_model`, the `colour_model`
getter and `clone_with_changes(colour_model=...)`, on the demo scene's
photographs. What the calibrations fit is tested in Rust
(`crates/sfmtool-core/src/reconstruction/colour_model/tests.rs` and its
`tests/operations.rs`); these tests check that the binding reaches them, with
its options, its progress and its errors. See
`specs/core/reconstruction/colour-model.md` and `specs/python-bindings.md`
§ "The colour model".
"""

import numpy as np
import pytest

from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import DemoScene

COLUMNS = [
    "image_exposure_offsets",
    "image_channel_offsets_rgb",
    "image_status",
    "image_exposure_offset_standard_errors",
    "image_channel_offset_standard_errors",
    "camera_vignetting_rgb_r2_r4_r6",
    "camera_vignetting_covered_radii",
    "camera_response_q2",
    "camera_response_covered_levels",
    "camera_response_status",
]

# The columns of uint8 codes; the others are float32.
STATUS_COLUMNS = ("image_status", "camera_response_status")

# The names a joint report's `camera_response_reasons` entry can give, with
# the figures each carries.
RESPONSE_REASONS = {
    "no_data": set(),
    "not_converged": set(),
    "not_increasing": set(),
    "not_better": {"levels_without", "levels_with"},
    "not_determined": {"z", "min_z", "coefficient_standard_error"},
}

# The same for a joint report's `camera_vignetting_reasons` entry.
VIGNETTING_REASONS = {
    "no_data": set(),
    "not_converged": set(),
    "not_determined": {"f", "p", "max_p", "standard_errors_stops_rgb"},
}


@pytest.fixture(scope="module")
def scene():
    return DemoScene.render()


@pytest.fixture(scope="module")
def recon(scene):
    return scene.reconstruction()


@pytest.fixture(scope="module")
def images(scene):
    return list(scene.photographs)


@pytest.fixture(scope="module")
def calibrated(recon, images):
    """The demo reconstruction calibrated jointly once for the module, the
    report, and the events its progress received."""
    events = []
    out, report = recon.calibrate_colour_model(
        images, progress=Progress(on_event=events.append)
    )
    return out, report, events


def writeable(model: dict) -> dict:
    """A copy of a colour model dict whose arrays can be written."""
    copy = {k: np.array(model[k]) for k in COLUMNS}
    calibration = model["calibration"]
    if calibration is not None:
        calibration = dict(calibration)
        calibration["image_connected_sets"] = np.array(
            calibration["image_connected_sets"]
        )
        calibration["options"] = dict(calibration["options"])
    copy["calibration"] = calibration
    return copy


def bits(model: dict) -> dict:
    """Each float column of a model dict as its bits, so NaNs compare."""
    return {
        k: np.asarray(model[k]).view(np.uint8 if k in STATUS_COLUMNS else np.uint32)
        for k in COLUMNS
    }


def test_a_joint_calibration_returns_the_calibrated_reconstruction_and_its_report(
    recon, calibrated
):
    out, report, events = calibrated
    assert report["state"] == "calibrated"
    assert report["calibrated_image_count"] == recon.image_count == 5
    assert report["image_calibrated"].tolist() == [True] * 5
    # The fit on every point met its tolerance short of the 20 rounds allowed.
    assert 1 <= report["rounds"] < 20
    assert report["converged"] is True
    assert report["point_count"] > 100
    for name in (
        "held_out_leftover_stops_rgb",
        "held_out_leftover_levels_rgb",
        "uncorrected_spread_stops_rgb",
    ):
        assert len(report[name]) == 3
    # The leftover in stored levels is a few levels, not a figure in stops.
    assert all(0.1 < v < 50 for v in report["held_out_leftover_levels_rgb"])
    assert report["image_exposure_offset_standard_errors_stops"].shape == (5,)
    assert report["image_channel_offset_standard_errors_stops"].shape == (5,)
    assert report["camera_covered_radii"].shape == (1,)
    # The camera's vignetting, as the report gives it and as the model holds
    # it: the figures the keep rule read, and the reason where it kept none.
    for name, shape in [
        ("camera_vignetting_log2_gains_at_covered_radii_rgb", (1, 3)),
        ("camera_vignetting_standard_errors_stops_rgb", (1, 3)),
        ("camera_vignetting_f_values", (1,)),
        ("camera_vignetting_p_values", (1,)),
    ]:
        assert report[name].shape == shape, name
        assert report[name].dtype == np.float32, name
        assert np.isfinite(report[name]).all(), name
    kept = bool(report["camera_keeps_vignetting"][0])
    p = float(report["camera_vignetting_p_values"][0])
    f = float(report["camera_vignetting_f_values"][0])
    assert 0 <= p <= 1 and f >= 0
    vignetting_reasons = report["camera_vignetting_reasons"]
    assert len(vignetting_reasons) == 1
    assert out.colour_model["camera_vignetting_rgb_r2_r4_r6"].any() == kept
    if kept:
        assert vignetting_reasons == [None]
        assert p < 0.05
    else:
        reason = vignetting_reasons[0]
        assert set(reason) == {"reason"} | VIGNETTING_REASONS[reason["reason"]]
        # The demo scene's five photographs are in five groups, and its fits
        # converge, so a curve not kept is one not told from none.
        assert reason["reason"] == "not_determined"
        assert reason["max_p"] == pytest.approx(0.05)
        assert reason["p"] == pytest.approx(p) and reason["p"] >= reason["max_p"]
        assert reason["f"] == pytest.approx(f)
        assert reason["standard_errors_stops_rgb"] == pytest.approx(
            report["camera_vignetting_standard_errors_stops_rgb"][0].tolist()
        )
    assert report["keep_passes"] in (1, 2)
    assert isinstance(report["judged_fit_returned"], bool)
    # The new value holds what the report says, and the input is unchanged.
    model = out.colour_model
    assert model["image_status"].tolist() == [1] * 5
    record = model["calibration"]
    assert record["point_count"] == report["point_count"]
    assert record["observation_count"] == report["observation_count"]
    np.testing.assert_array_equal(
        record["held_out_leftover_stops_rgb"],
        np.float32(report["held_out_leftover_stops_rgb"]),
    )
    np.testing.assert_array_equal(
        record["image_connected_sets"], report["image_connected_sets"]
    )
    np.testing.assert_array_equal(
        model["camera_vignetting_covered_radii"], report["camera_covered_radii"]
    )
    for part in ("exposure_offset", "channel_offset"):
        np.testing.assert_array_equal(
            model[f"image_{part}_standard_errors"],
            report[f"image_{part}_standard_errors_stops"],
        )
    np.testing.assert_array_equal(
        record["held_out_leftover_levels_rgb"],
        np.float32(report["held_out_leftover_levels_rgb"]),
    )
    # The records' share of the leftover: a half fit reads about half of an
    # image's views, so the mean of one over their weight is near twice the
    # images over the observations, and more where the halves are uneven or a
    # point has few views, each view of `n` counting `1 - 1/n`.
    ratio = report["held_out_record_variance_ratio_chromatic"]
    assert record["held_out_record_variance_ratio_chromatic"] == ratio
    even = 2 * recon.image_count / report["observation_count"]
    assert 0.9 * even < ratio < 1.5 * even
    # Five images give no point the six views the figures of the view-direction
    # terms are read from, so there is no term, and the records are the same
    # part of both parts.
    assert report["held_out_record_variance_ratio_common"] == ratio
    assert record["held_out_record_variance_ratio_common"] == ratio
    assert report["view_direction_term"] is None
    assert record["view_direction_term"] is None
    assert not out.point_view_direction_status.any()
    # The spread of one view's own error, without the noise of the views each
    # view is read against, is near the leftover and not equal to it.
    for part in ("common", "chromatic"):
        spread = report[f"held_out_view_spread_{part}_stops"]
        assert record[f"held_out_view_spread_{part}_stops"] == spread
        leftover = report[f"held_out_leftover_{part}_stops"]
        assert 0.7 * leftover < spread < 1.4 * leftover
        assert spread != leftover
    # The camera's response, as the report gives it and as the model holds it.
    calibrated_response = report["camera_response_calibrated"]
    assert calibrated_response.dtype == np.bool_
    for name, dtype in [
        ("camera_response_coefficients", np.float32),
        ("camera_response_covered_levels", np.float32),
        ("camera_response_log2_gains_at_covered_levels", np.float32),
        ("camera_response_coefficient_standard_errors", np.float32),
        ("camera_response_z_values", np.float32),
    ]:
        assert report[name].shape == (1,), name
        assert report[name].dtype == dtype, name
    np.testing.assert_array_equal(
        model["camera_response_q2"], report["camera_response_coefficients"]
    )
    np.testing.assert_array_equal(
        model["camera_response_covered_levels"],
        report["camera_response_covered_levels"],
    )
    assert model["camera_response_status"].tolist() == [int(calibrated_response[0])]
    assert 128 < report["camera_response_covered_levels"][0] <= 255
    reasons = report["camera_response_reasons"]
    assert len(reasons) == 1
    error = report["camera_response_coefficient_standard_errors"][0]
    z = report["camera_response_z_values"][0]
    if calibrated_response[0]:
        assert reasons == [None]
        # `b·q²` at the covered level, with the gain negative where `b` is.
        q = (report["camera_response_covered_levels"][0] - 128) / 127
        assert report["camera_response_log2_gains_at_covered_levels"][0] == (
            pytest.approx(report["camera_response_coefficients"][0] * q * q, rel=1e-5)
        )
        # Kept at three standard errors or more from zero.
        assert z >= 3
        assert z == pytest.approx(
            abs(report["camera_response_coefficients"][0]) / error, rel=1e-6
        )
    else:
        assert report["camera_response_coefficients"].tolist() == [0.0]
        assert report["camera_response_log2_gains_at_covered_levels"].tolist() == [0.0]
        reason = reasons[0]
        assert set(reason) == {"reason"} | RESPONSE_REASONS[reason["reason"]]
        if reason["reason"] == "not_determined":
            assert reason["z"] < reason["min_z"] == 3
            assert reason["z"] == pytest.approx(float(z))
            assert reason["coefficient_standard_error"] == pytest.approx(float(error))
        if reason["reason"] in ("no_data", "not_better"):
            # Refused before the jackknife: no standard error was read.
            assert np.isnan(error) and np.isnan(z)
    assert record["options"]["sampler"] == "per_view"
    assert not out.colour_model_is_identity
    assert recon.colour_model_is_identity
    assert recon.colour_model["calibration"] is None
    # The phases of the run, in order.
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered.index("render tiles") < entered.index("fit colour model")


def test_the_getter_and_the_report_hand_out_read_only_arrays(calibrated):
    out, report, _ = calibrated
    model = out.colour_model
    for name in COLUMNS:
        with pytest.raises(ValueError, match="read-only"):
            model[name][...] = 0
    with pytest.raises(ValueError, match="read-only"):
        model["calibration"]["image_connected_sets"][0] = 7
    for name in (
        "image_calibrated",
        "image_connected_sets",
        "image_observation_counts",
        "image_exposure_offset_standard_errors_stops",
        "image_channel_offset_standard_errors_stops",
        "camera_keeps_vignetting",
        "camera_covered_radii",
        "camera_vignetting_log2_gains_at_covered_radii_rgb",
        "camera_vignetting_standard_errors_stops_rgb",
        "camera_vignetting_f_values",
        "camera_vignetting_p_values",
        "camera_response_coefficients",
        "camera_response_covered_levels",
        "camera_response_log2_gains_at_covered_levels",
        "camera_response_calibrated",
        "camera_response_coefficient_standard_errors",
        "camera_response_z_values",
    ):
        with pytest.raises(ValueError, match="read-only"):
            report[name][0] = 0
    # A new dict on each read.
    assert out.colour_model is not model


def test_the_options_reach_the_calibration_and_are_checked(recon, images):
    out, report = recon.calibrate_colour_model(
        images, max_rounds=1, tolerance_stops=0.0, sampler="bilinear"
    )
    assert report["rounds"] == 1
    # A fit ends on its tolerance after a round that changes every value by
    # less than it, which no round does at a tolerance of 0, so every fit
    # ends on its one round not converged: the report says so, and neither
    # the camera's vignetting nor its response is kept, for that reason.
    assert report["converged"] is False
    assert report["camera_response_reasons"] == [{"reason": "not_converged"}]
    assert report["camera_vignetting_reasons"] == [{"reason": "not_converged"}]
    assert report["camera_keeps_vignetting"].tolist() == [False]
    options = out.colour_model["calibration"]["options"]
    assert options["max_rounds"] == 1
    assert options["tolerance_stops"] == 0.0
    assert options["sampler"] == "bilinear"
    with pytest.raises(ValueError, match="trim_share"):
        recon.calibrate_colour_model(images, trim_share=0.0)
    with pytest.raises(ValueError, match="min_observations"):
        recon.calibrate_colour_model(images, min_observations=1)
    with pytest.raises(ValueError, match="unknown sampler"):
        recon.calibrate_colour_model(images, sampler="nearest")
    with pytest.raises(OverflowError):
        recon.calibrate_colour_model(images, min_texels=-1)
    with pytest.raises(TypeError):
        recon.calibrate_uncalibrated_images(images, max_rounds=1)
    with pytest.raises(ValueError, match="5 views, got 4"):
        recon.calibrate_colour_model(images[:4])
    # A setting out of range is refused before the images are looked at.
    with pytest.raises(ValueError, match="trim_share"):
        recon.calibrate_colour_model(object(), trim_share=0.0)
    with pytest.raises(ValueError, match="min_texels"):
        recon.calibrate_uncalibrated_images(object(), min_texels=0)


def test_the_left_out_views_reach_the_calibration_and_are_checked(
    recon, images, calibrated
):
    whole, report, _ = calibrated
    none = np.zeros(recon.observation_count, dtype=bool)
    # With every flag False the result is the one of the call without them.
    _, unset = recon.calibrate_colour_model(images, left_out_views=none)
    for key in ("observation_count", "held_out_leftover_common_stops"):
        assert unset[key] == report[key], key
    # Leaving out every view in one image leaves it not calibrated, with none
    # of its observations used.
    flags = recon.track_image_indexes == 2
    out, left = recon.calibrate_colour_model(images, left_out_views=flags)
    assert left["image_observation_counts"][2] == 0
    assert report["image_observation_counts"][2] > 0
    assert left["image_calibrated"].tolist() == [True, True, False, True, True]
    # The reconstruction keeps the observations.
    assert out.observation_count == whole.observation_count
    with pytest.raises(ValueError, match="left-out"):
        recon.calibrate_colour_model(images, left_out_views=none[:-1])
    with pytest.raises(TypeError):
        recon.calibrate_colour_model(images, left_out_views=none.astype(np.uint8))
    with pytest.raises(TypeError):
        recon.calibrate_colour_model(images, left_out_views=none[None])


def test_a_cancelled_progress_raises_interrupted_error(recon, images, calibrated):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        recon.calibrate_colour_model(images, progress=progress)
    with pytest.raises(InterruptedError):
        calibrated[0].calibrate_uncalibrated_images(images, progress=progress)


def test_the_images_not_calibrated_are_calibrated_and_the_rest_kept(calibrated, images):
    out = calibrated[0]
    before = out.colour_model
    reset = writeable(before)
    reset["image_exposure_offsets"][2] = 0
    reset["image_channel_offsets_rgb"][2] = 0
    reset["image_status"][2] = 0
    reset["image_exposure_offset_standard_errors"][2] = np.nan
    reset["image_channel_offset_standard_errors"][2] = np.nan
    one_reset = out.clone_with_changes(colour_model=reset)
    assert one_reset.colour_model["image_status"].tolist() == [1, 1, 0, 1, 1]

    events = []
    added, report = one_reset.calibrate_uncalibrated_images(
        images, progress=Progress(on_event=events.append)
    )
    assert report["image_outcomes"] == [
        "already_calibrated",
        "already_calibrated",
        "newly_calibrated",
        "already_calibrated",
        "already_calibrated",
    ]
    assert (
        report["already_calibrated"],
        report["newly_calibrated"],
        report["not_calibrated"],
    ) == (4, 1, 0)
    assert report["not_calibrated_reasons"] == [None] * 5
    assert report["image_observation_counts"][2] > 0
    for part in ("exposure_offset", "channel_offset"):
        errors = report[f"image_{part}_standard_errors_stops"]
        assert np.isnan(errors[[0, 1, 3, 4]]).all()
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered.index("render tiles") < entered.index("fit colour records")

    after = added.colour_model
    assert after["image_status"].tolist() == [1] * 5
    # Image 2 is back near its joint record; every other value is the joint
    # calibration's bit for bit.
    joint = before["image_exposure_offsets"][2]
    assert abs(after["image_exposure_offsets"][2] - joint) < 0.03
    others = [0, 1, 3, 4]
    was, now = bits(before), bits(after)
    for name in COLUMNS:
        if name.startswith("image_"):
            np.testing.assert_array_equal(now[name][others], was[name][others])
        else:
            np.testing.assert_array_equal(now[name], was[name])
    # The record still describes the joint calibration.
    for key in (
        "point_count",
        "observation_count",
        "held_out_leftover_stops_rgb",
        "held_out_leftover_common_stops",
        "held_out_leftover_chromatic_stops",
        "held_out_view_spread_common_stops",
        "held_out_view_spread_chromatic_stops",
        "held_out_record_variance_ratio_common",
        "held_out_record_variance_ratio_chromatic",
        "view_direction_term",
        "options",
    ):
        assert after["calibration"][key] == before["calibration"][key]
    np.testing.assert_array_equal(
        after["calibration"]["image_connected_sets"], report["image_connected_sets"]
    )

    # Judged against a leftover far below what its views scatter, with a
    # chromatic leftover of 0, image 2 is left not calibrated, and the reason
    # names its channel offsets, where nothing is below the leftover, with
    # the two figures.
    strict = writeable(reset)
    strict["calibration"]["held_out_leftover_common_stops"] = 1e-4
    strict["calibration"]["held_out_leftover_chromatic_stops"] = 0.0
    _, report = out.clone_with_changes(
        colour_model=strict
    ).calibrate_uncalibrated_images(images)
    assert report["image_outcomes"][2] == "not_calibrated"
    errors = report["image_channel_offset_standard_errors_stops"]
    assert report["not_calibrated_reasons"] == [
        None,
        None,
        {
            "reason": "standard_error",
            "part": "channel_offsets",
            "standard_error_stops": float(errors[2]),
            "held_out_leftover_stops": 0.0,
        },
        None,
        None,
    ]


def test_images_are_not_calibrated_on_their_own_without_a_joint_calibration(
    recon, images, calibrated
):
    refusal = recon.calibrate_uncalibrated_images_refusal
    assert "no calibrated image" in refusal
    assert calibrated[0].calibrate_uncalibrated_images_refusal is None
    with pytest.raises(ValueError, match="no calibrated image"):
        recon.calibrate_uncalibrated_images(images)
    # It is refused before the images are looked at.
    with pytest.raises(ValueError, match="no calibrated image"):
        recon.calibrate_uncalibrated_images(object())
    with pytest.raises(ValueError) as raised:
        recon.calibrate_uncalibrated_images(images)
    assert str(raised.value) == refusal


def test_dropping_the_colour_model_leaves_the_identity_model(recon, calibrated):
    dropped, what = calibrated[0].drop_colour_model()
    # Every one of the five images was calibrated; whether the camera kept a
    # curve is the calibration's report.
    assert what == {
        "calibrated_images": 5,
        "cameras_with_vignetting": int(calibrated[1]["camera_keeps_vignetting"][0]),
        "cameras_with_response": int(calibrated[1]["camera_response_calibrated"][0]),
    }
    again, nothing = dropped.drop_colour_model()
    assert nothing == {
        "calibrated_images": 0,
        "cameras_with_vignetting": 0,
        "cameras_with_response": 0,
    }
    # A model whose camera has a calibrated response counts it.
    given = writeable(calibrated[0].colour_model)
    given["camera_response_q2"][0] = -0.75
    given["camera_response_covered_levels"][0] = 230.0
    given["camera_response_status"][0] = 1
    _, what = calibrated[0].clone_with_changes(colour_model=given).drop_colour_model()
    assert what["cameras_with_response"] == 1
    assert dropped.colour_model_is_identity
    model = dropped.colour_model
    assert model["calibration"] is None
    assert model["image_status"].tolist() == [0] * 5
    assert not model["camera_vignetting_covered_radii"].any()
    for name in ("camera_response_q2", "camera_response_covered_levels"):
        assert model[name].tolist() == [0.0], name
    assert model["camera_response_status"].tolist() == [0]
    assert not calibrated[0].colour_model_is_identity, "the input is unchanged"


def test_clone_with_changes_sets_a_model_by_hand_with_full_validation(calibrated):
    out = calibrated[0]
    given = writeable(out.colour_model)
    given["image_exposure_offsets"] += np.float32(0.25)
    changed = out.clone_with_changes(colour_model=given)
    np.testing.assert_array_equal(
        changed.colour_model["image_exposure_offsets"], given["image_exposure_offsets"]
    )
    assert changed.content_xxh128 == ""
    # None is the identity model.
    assert out.clone_with_changes(colour_model=None).colour_model_is_identity
    # The dict the getter gives sets the same model.
    same = out.clone_with_changes(colour_model=out.colour_model).colour_model
    for name in COLUMNS:
        np.testing.assert_array_equal(bits(same)[name], bits(out.colour_model)[name])
    assert same["calibration"]["options"] == out.colour_model["calibration"]["options"]
    # The model given is set after the other keyword arguments are applied:
    # an image renamed in the same call, which the call would carry as not
    # calibrated, holds the record given.
    names = list(out.image_names)
    names[0] = "renamed.jpg"
    carried = out.clone_with_changes(image_names=names)
    assert carried.colour_model["image_status"].tolist() == [0, 1, 1, 1, 1]
    both = out.clone_with_changes(image_names=names, colour_model=out.colour_model)
    assert both.image_names[0] == "renamed.jpg"
    assert both.colour_model["image_status"].tolist() == [1] * 5

    def refused(error, match, **change):
        model = writeable(out.colour_model)
        for key, value in change.items():
            model[key] = value
        with pytest.raises(error, match=match):
            out.clone_with_changes(colour_model=model)

    # Another image count, offsets that do not sum to zero, a record on an
    # image that is not calibrated, an unknown key and a wrong dtype.
    refused(
        ValueError,
        "colour_model",
        image_exposure_offsets=np.zeros(4, dtype=np.float32),
    )
    offsets = np.array(out.colour_model["image_channel_offsets_rgb"])
    offsets[0, 0] += 0.5
    refused(ValueError, "sum to", image_channel_offsets_rgb=offsets)
    status = np.array(out.colour_model["image_status"])
    status[0] = 0
    refused(ValueError, "not calibrated", image_status=status)
    refused(ValueError, "unexpected key", vignetting=1)
    # A response that is not calibrated with a coefficient, and a covered
    # level past the stored scale.
    refused(
        ValueError,
        "response is not calibrated and its coefficient is -0.5",
        camera_response_q2=np.full(1, -0.5, dtype=np.float32),
        camera_response_status=np.zeros(1, dtype=np.uint8),
    )
    refused(
        ValueError,
        "camera_response_covered_levels row 0 is 256",
        camera_response_covered_levels=np.full(1, 256.0, dtype=np.float32),
    )
    refused(
        TypeError,
        r"colour_model\['camera_response_covered_levels'\] must be a 1D float32",
        camera_response_covered_levels=np.zeros((1, 1), dtype=np.float32),
    )
    refused(
        TypeError,
        "float32",
        image_exposure_offsets=np.zeros(5, dtype=np.float64),
    )
    # An identity model of other counts, which a written dict may hold, is
    # not this reconstruction's.
    identity = writeable(out.drop_colour_model()[0].colour_model)
    identity["image_exposure_offsets"] = np.zeros(4, dtype=np.float32)
    identity["image_channel_offsets_rgb"] = np.zeros((4, 3), dtype=np.float32)
    identity["image_status"] = np.zeros(4, dtype=np.uint8)
    identity["image_exposure_offset_standard_errors"] = np.full(
        4, np.nan, dtype=np.float32
    )
    identity["image_channel_offset_standard_errors"] = np.full(
        4, np.nan, dtype=np.float32
    )
    with pytest.raises(ValueError, match="colour_model"):
        out.clone_with_changes(colour_model=identity)
    # A missing column raises KeyError naming it, as every dict `write_sfmr`
    # and `from_data` take does; a missing `calibration` is `None`.
    for name in ("image_status", "camera_response_status"):
        missing = writeable(out.colour_model)
        del missing[name]
        with pytest.raises(KeyError, match=name):
            out.clone_with_changes(colour_model=missing)
    no_record = writeable(out.drop_colour_model()[0].colour_model)
    del no_record["calibration"]
    assert out.clone_with_changes(colour_model=no_record).colour_model_is_identity
