# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfm xform --calibrate-colour-model` and `--drop-colour-model`, end to end.

The runs are on a copy of the seoul_bull ground truth and its photographs in
a temporary directory, which is the copy's workspace. One joint calibration is
shared by the module; it calibrates no response. A calibrated response is
given to a copy of its result by hand, to be dropped: no test here runs a
calibration that keeps a response, which the core's tests do on synthetic
tiles. See
`specs/cli/reconstruction/xform/calibrate-colour-model-command.md` and
`specs/cli/reconstruction/xform/drop-colour-model-command.md`.
"""

import re
import shutil

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_sfmr_metadata, verify_sfmr
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import CalibrateColourModelTransform
from sfmtool.xform._arg_parser import parse_calibrate_colour_model_params
from sfmtool.xform._colour_model import _joint_summary, _uncalibrated_summary

from ..conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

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


def _xform(workspace, source, output, *steps):
    return CliRunner().invoke(
        main, ["xform", str(workspace / source), str(workspace / output), *steps]
    )


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A workspace with the seoul_bull photographs and the ground truth as
    ``ground_truth.sfmr``, and that ground truth calibrated jointly once as
    ``calibrated.sfmr``, with the command's output."""
    workspace_dir = tmp_path_factory.mktemp("colour_model")
    marker = SEOUL_BULL_DIR / ".sfm-workspace.json"
    shutil.copy(marker, workspace_dir / marker.name)
    for image in SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"):
        shutil.copy(image, workspace_dir / image.name)
    shutil.copy(SEOUL_BULL_GROUND_TRUTH, workspace_dir / "ground_truth.sfmr")
    result = _xform(
        workspace_dir,
        "ground_truth.sfmr",
        "calibrated.sfmr",
        "--calibrate-colour-model",
    )
    assert result.exit_code == 0, result.output
    return workspace_dir, result.output


def test_the_option_takes_which_images_to_calibrate():
    assert parse_calibrate_colour_model_params("").images == "all"
    assert parse_calibrate_colour_model_params("images=all").images == "all"
    assert (
        parse_calibrate_colour_model_params("images=uncalibrated").images
        == "uncalibrated"
    )
    for bad, match in (
        ("images=some", "is not all or uncalibrated"),
        ("rounds=3", "Unknown --calibrate-colour-model key 'rounds'"),
        ("uncalibrated", "expected key=value"),
    ):
        with pytest.raises(click.UsageError, match=match):
            parse_calibrate_colour_model_params(bad)
    with pytest.raises(ValueError):
        CalibrateColourModelTransform(images="some")


def test_a_joint_calibration_is_saved_and_its_summary_states_the_file(workspace):
    workspace_dir, output = workspace
    path = workspace_dir / "calibrated.sfmr"
    assert read_sfmr_metadata(path)["version"] == 21
    verify_sfmr(path)
    recon = SfmrReconstruction.load(path)
    model = recon.colour_model
    record = model["calibration"]
    assert model["image_status"].tolist() == [1] * 17
    # The calibration stored the colour test it read through the model, at
    # the default settings of clearing inconsistent colour.
    test = record["colour_test"]
    assert test is not None and test["bar"] > 0
    assert test["resolution"] == 24
    assert test["options"]["texel_quantile"] == 0.9973
    match = re.search(
        r"  Calibrated 17 of 17 images from (\d+) points and (\d+) observations "
        r"in (\d+) rounds\n",
        output,
    )
    assert match, output
    assert int(match[1]) == record["point_count"]
    assert int(match[2]) == record["observation_count"]
    # The pattern ends on the count of rounds, so the fit on every point met
    # its tolerance: it ends in 3 of the 20 rounds allowed.
    assert 1 <= int(match[3]) < 20
    leftover = record["held_out_leftover_stops_rgb"]
    levels = record["held_out_leftover_levels_rgb"]
    assert (
        f"  Held-out leftover: R {leftover[0]:.3f}, G {leftover[1]:.3f}, "
        f"B {leftover[2]:.3f} stops (common "
        f"{record['held_out_leftover_common_stops']:.3f}, chromatic "
        f"{record['held_out_leftover_chromatic_stops']:.3f}); R {levels[0]:.1f}, "
        f"G {levels[1]:.1f}, B {levels[2]:.1f} stored levels\n"
    ) in output
    figures = record["view_direction_term"]
    assert (
        f"  View-direction terms: at {figures['point_count']} of "
        f"{record['point_count']} points, leftover {figures['leftover_stops']:.3f} "
    ) in output
    # The terms are the points' own, zero where a point has none.
    fitted = recon.point_view_direction_status == 1
    assert fitted.sum() == figures["point_count"] >= 20
    coefficients = recon.point_view_direction_coefficients
    assert (coefficients[fitted] != 0).any(axis=1).all()
    assert (coefficients[~fitted] == 0).all()
    # seoul_bull's camera has data for a response and its response is not
    # calibrated, so the summary lists it with a reason. Which reason is not
    # pinned: it is `not_better`, the camera's leftover in stored levels
    # higher with the response by 0.009 (2.888 against 2.897), too close to
    # pin; the reasons themselves are tested in Rust, on constructed cases
    # with wide margins.
    assert model["camera_response_status"].tolist() == [0]
    assert "  Response calibrated: by no camera\n" in output
    assert "  Response not calibrated: camera 0 (" in output
    radius = model["camera_vignetting_covered_radii"][0]
    if model["camera_vignetting_rgb_r2_r4_r6"].any():
        assert f"  Vignetting kept: camera 0 to radius {radius:.2f}\n" in output
    else:
        assert "  Vignetting kept: by no camera\n" in output
    assert "Left not calibrated" not in output
    assert output.index("  Vignetting kept") < output.index("  Response calibrated")
    # The run's stages and their notes come before the summary.
    assert output.index("  render tiles...") < output.index("  fit colour model...")
    assert output.index("  fit colour model...") < output.index("  Calibrated 17")
    # The input's own file is the identity model.
    assert SfmrReconstruction.load(
        workspace_dir / "ground_truth.sfmr"
    ).colour_model_is_identity


def test_an_image_reset_is_calibrated_on_its_own_and_the_rest_kept(workspace):
    workspace_dir, _ = workspace
    calibrated = SfmrReconstruction.load(workspace_dir / "calibrated.sfmr")
    before = calibrated.colour_model
    reset = {k: np.array(before[k]) for k in COLUMNS}
    reset["calibration"] = before["calibration"]
    reset["image_exposure_offsets"][2] = 0
    reset["image_channel_offsets_rgb"][2] = 0
    reset["image_status"][2] = 0
    reset["image_exposure_offset_standard_errors"][2] = np.nan
    reset["image_channel_offset_standard_errors"][2] = np.nan
    calibrated.clone_with_changes(colour_model=reset).save(
        str(workspace_dir / "reset.sfmr"), operation="test"
    )

    result = _xform(
        workspace_dir,
        "reset.sfmr",
        "added.sfmr",
        "--calibrate-colour-model",
        "images=uncalibrated",
    )
    assert result.exit_code == 0, result.output
    record = before["calibration"]
    leftover = record["held_out_leftover_stops_rgb"]
    common = record["held_out_leftover_common_stops"]
    chromatic = record["held_out_leftover_chromatic_stops"]
    after = SfmrReconstruction.load(workspace_dir / "added.sfmr").colour_model
    views = re.search(
        r"  Newly calibrated: seoul_bull_sculpture_03\.jpg \((\d+) views\)\n",
        result.output,
    )
    assert views, result.output
    assert int(views[1]) > 0
    assert (
        "  Calibrated 1 of 1 image that was not calibrated, against the "
        f"leftover {common:.3f} common and {chromatic:.3f} chromatic "
        "stops; 16 were calibrated already\n"
    ) in result.output
    # A calibration of the images not calibrated says nothing of responses.
    assert "Response" not in result.output
    assert after["image_status"].tolist() == [1] * 17
    assert (
        abs(after["image_exposure_offsets"][2] - before["image_exposure_offsets"][2])
        < 0.05
    )
    others = [i for i in range(17) if i != 2]
    for name in COLUMNS:
        was, now = np.asarray(before[name]), np.asarray(after[name])
        if name.startswith("image_"):
            was, now = was[others], now[others]
        assert was.tobytes() == now.tobytes(), name
    assert after["calibration"]["point_count"] == before["calibration"]["point_count"]
    assert after["calibration"]["held_out_leftover_stops_rgb"] == leftover


def test_the_summary_prints_why_each_image_was_left_not_calibrated():
    """The step formats the report's reasons; the reasons themselves are
    tested in Rust and in the binding's tests."""
    report = {
        "image_outcomes": [
            "already_calibrated",
            "newly_calibrated",
            "not_calibrated",
            "not_calibrated",
        ],
        "already_calibrated": 1,
        "newly_calibrated": 1,
        "not_calibrated": 2,
        "held_out_leftover_common_stops": 0.1,
        "held_out_leftover_chromatic_stops": 0.08,
        "image_observation_counts": np.array([0, 40, 0, 3], dtype=np.uint32),
        "not_calibrated_reasons": [
            None,
            None,
            {"reason": "no_comparable_view"},
            {
                "reason": "standard_error",
                "part": "channel_offsets",
                "standard_error_stops": 0.2,
                "held_out_leftover_stops": 0.08,
            },
        ],
    }
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert _uncalibrated_summary(report, names) == [
        "  Calibrated 1 of 3 images that were not calibrated, against the "
        "leftover 0.100 common and 0.080 chromatic stops; 1 was calibrated already",
        "  Newly calibrated: b.jpg (40 views)",
        "  Left not calibrated: c.jpg (no view that can be compared with "
        "calibrated views), d.jpg (standard error 0.200 stops of its channel "
        "offsets, not below 0.080)",
    ]
    report["image_outcomes"] = ["already_calibrated"] * 4
    report["not_calibrated_reasons"] = [None] * 4
    report.update(already_calibrated=4, newly_calibrated=0, not_calibrated=0)
    assert _uncalibrated_summary(report, names) == [
        "  Every one of the 4 images is calibrated already"
    ]
    assert _uncalibrated_summary(report, names[:1]) == [
        "  The one image is calibrated already"
    ]


def test_each_summary_sentence_reads_for_one_and_for_many():
    one = {
        "image_outcomes": ["newly_calibrated", "already_calibrated"],
        "already_calibrated": 1,
        "newly_calibrated": 1,
        "not_calibrated": 0,
        "held_out_leftover_common_stops": 0.1,
        "held_out_leftover_chromatic_stops": 0.08,
        "image_observation_counts": np.array([1, 0], dtype=np.uint32),
        "not_calibrated_reasons": [None, None],
    }
    assert _uncalibrated_summary(one, ["a.jpg", "b.jpg"]) == [
        "  Calibrated 1 of 1 image that was not calibrated, against the "
        "leftover 0.100 common and 0.080 chromatic stops; 1 was calibrated already",
        "  Newly calibrated: a.jpg (1 view)",
    ]
    joint = {
        "calibrated_image_count": 1,
        "view_direction_term": None,
        "point_count": 1,
        "observation_count": 1,
        "rounds": 1,
        "converged": True,
        "held_out_leftover_stops_rgb": [0.1, 0.08, 0.12],
        "held_out_leftover_common_stops": 0.09,
        "held_out_leftover_chromatic_stops": 0.03,
        "camera_keeps_vignetting": np.array([False]),
        "camera_vignetting_reasons": [{"reason": "no_data"}],
        "camera_covered_radii": np.array([0.5], dtype=np.float32),
        "held_out_leftover_levels_rgb": [5.0, 4.0, 6.0],
        "camera_response_calibrated": np.array([False]),
        "camera_response_covered_levels": np.array([0.0], dtype=np.float32),
        "camera_response_log2_gains_at_covered_levels": np.array(
            [0.0], dtype=np.float32
        ),
        "camera_response_reasons": [{"reason": "no_data"}],
        "image_calibrated": np.array([True]),
    }
    assert _joint_summary(joint, ["a.jpg"])[0] == (
        "  Calibrated 1 of 1 image from 1 point and 1 observation in 1 round"
    )
    joint.update(point_count=2, observation_count=3, rounds=4)
    assert _joint_summary(joint, ["a.jpg", "b.jpg"])[0] == (
        "  Calibrated 1 of 2 images from 2 points and 3 observations in 4 rounds"
    )
    # A fit on every point that ended on the most rounds allowed without
    # meeting its tolerance.
    joint.update(rounds=20, converged=False)
    assert _joint_summary(joint, ["a.jpg", "b.jpg"])[0] == (
        "  Calibrated 1 of 2 images from 2 points and 3 observations in 20 rounds, "
        "the most allowed, without meeting the tolerance"
    )


def _joint_report(responses: list[tuple]) -> dict:
    """A joint report of one calibrated image whose cameras' responses are
    `responses`: per camera, whether it is calibrated, its covered level, its
    `log2_response` there and its reason."""
    count = len(responses)
    return {
        "calibrated_image_count": 1,
        "point_count": 2,
        "observation_count": 3,
        "rounds": 4,
        "converged": True,
        "held_out_leftover_stops_rgb": [0.107, 0.136, 0.223],
        "held_out_leftover_common_stops": 0.15,
        "held_out_leftover_chromatic_stops": 0.059,
        "held_out_leftover_levels_rgb": [5.52, 5.449, 6.16],
        "view_direction_term": None,
        "camera_keeps_vignetting": np.array([True] + [False] * (count - 1)),
        "camera_vignetting_reasons": [None] + [{"reason": "no_data"}] * (count - 1),
        "camera_covered_radii": np.full(count, 0.81, dtype=np.float32),
        "camera_response_calibrated": np.array([r[0] for r in responses]),
        "camera_response_covered_levels": np.array(
            [r[1] for r in responses], dtype=np.float32
        ),
        "camera_response_log2_gains_at_covered_levels": np.array(
            [r[2] for r in responses], dtype=np.float32
        ),
        "camera_response_reasons": [r[3] for r in responses],
        "image_calibrated": np.array([True]),
    }


def test_the_summary_states_each_cameras_response():
    """The step formats the report's responses and their reasons; the
    reasons themselves are tested in Rust and in the binding's tests."""
    one = _joint_report([(True, 236.4, -1.2774, None)])
    assert _joint_summary(one, ["a.jpg"])[1:] == [
        "  Held-out leftover: R 0.107, G 0.136, B 0.223 stops (common 0.150, "
        "chromatic 0.059); R 5.5, G 5.4, B 6.2 stored levels",
        "  View-direction terms: at no point",
        "  Vignetting kept: camera 0 to radius 0.81",
        "  Response calibrated: camera 0 to stored level 236, -1.28 stops there",
    ]
    many = _joint_report(
        [
            (True, 236.4, -1.2774, None),
            (
                False,
                215.0,
                0.0,
                {
                    "reason": "not_determined",
                    "z": 1.366,
                    "min_z": 3.0,
                    "coefficient_standard_error": 1.039,
                },
            ),
            (False, 0.0, 0.0, {"reason": "no_data"}),
            (
                False,
                208.0,
                0.0,
                {
                    "reason": "not_better",
                    "levels_without": 2.9433,
                    "levels_with": 2.9516,
                },
            ),
            (False, 240.0, 0.0, {"reason": "not_increasing"}),
            (True, 211.0, -2.384, None),
            (False, 220.0, 0.0, {"reason": "not_converged"}),
            (
                False,
                230.0,
                0.0,
                {
                    "reason": "not_determined",
                    "z": 0.0,
                    "min_z": 3.0,
                    "coefficient_standard_error": float("inf"),
                },
            ),
        ]
    )
    assert _joint_summary(many, ["a.jpg"])[4:] == [
        "  Response calibrated: camera 0 to stored level 236, -1.28 stops there, "
        "camera 5 to stored level 211, -2.38 stops there",
        "  Response not calibrated: camera 1 (not determined: its coefficient is 1.37 "
        "standard errors from zero, under the 3 needed), camera 3 (not better: "
        "held-out leftover 2.95 stored levels with the response, not below 2.94 "
        "without), camera 4 (not "
        "increasing: the curve of a fit of its response is not strictly increasing, "
        "so two stored levels would stand for one light), camera 6 (not converged: a "
        "fit of its response did not meet the tolerance in the rounds allowed), "
        "camera 7 (not determined: its views are in fewer than three groups of "
        "photographs, too few for a standard error)",
    ]
    # No camera calibrated, and the one left so had no data: no line of
    # reasons.
    none = _joint_report([(False, 0.0, 0.0, {"reason": "no_data"})])
    assert _joint_summary(none, ["a.jpg"])[4:] == [
        "  Response calibrated: by no camera"
    ]


def test_the_summary_counts_the_points_with_a_view_direction_term():
    """The step formats the figures of the report's view-direction terms;
    the figures themselves are tested in Rust."""
    report = _joint_report([(False, 0.0, 0.0, {"reason": "no_data"})])
    report["point_count"] = 259
    report["view_direction_term"] = {
        "leftover_stops": 0.0554,
        "leftover_without_term_stops": 0.0816,
        "coefficient_spread_stops": 0.15,
        "gain_noise_factor": 1.5,
        "min_views": 6,
        "point_count": 114,
    }
    assert _joint_summary(report, ["a.jpg"])[2] == (
        "  View-direction terms: at 114 of 259 points, leftover 0.055 stops with "
        "them and 0.082 without"
    )


def test_the_summary_states_each_cameras_vignetting():
    """The step formats the report's vignetting and the reasons a camera
    keeps none; the reasons themselves are tested in Rust."""
    report = _joint_report([(False, 0.0, 0.0, {"reason": "no_data"})] * 5)
    report["camera_keeps_vignetting"] = np.array([True, False, False, True, False])
    report["camera_covered_radii"] = np.array(
        [0.69, 0.0, 0.7, 0.684, 0.5], dtype=np.float32
    )
    report["camera_vignetting_reasons"] = [
        None,
        {"reason": "no_data"},
        {
            "reason": "not_determined",
            "f": 4.21,
            "p": 0.3312,
            "max_p": 0.05,
            "standard_errors_stops_rgb": [0.01, 0.012, 0.02],
        },
        None,
        {"reason": "not_converged"},
    ]
    assert _joint_summary(report, ["a.jpg"])[3:5] == [
        "  Vignetting kept: camera 0 to radius 0.69, camera 3 to radius 0.68",
        "  Vignetting not kept: camera 2 (not determined: its curve is not told "
        "from none, p 0.331, not under the 0.05 needed), camera 4 (not converged: "
        "a fit of its curve did not meet the tolerance in the rounds allowed)",
    ]
    # A camera whose views are in too few groups of photographs has infinite
    # standard errors; a camera with no data is not listed, so with only
    # such cameras there is no line of reasons.
    report["camera_keeps_vignetting"] = np.array([False] * 5)
    report["camera_vignetting_reasons"] = [{"reason": "no_data"}] * 4 + [
        {
            "reason": "not_determined",
            "f": 0.0,
            "p": 1.0,
            "max_p": 0.05,
            "standard_errors_stops_rgb": [float("inf")] * 3,
        }
    ]
    assert _joint_summary(report, ["a.jpg"])[3:5] == [
        "  Vignetting kept: by no camera",
        "  Vignetting not kept: camera 4 (not determined: its views are in fewer "
        "than four groups of photographs, too few to tell a curve from none)",
    ]
    report["camera_vignetting_reasons"] = [{"reason": "no_data"}] * 5
    assert _joint_summary(report, ["a.jpg"])[3:5] == [
        "  Vignetting kept: by no camera",
        "  Response calibrated: by no camera",
    ]


def test_a_calibrated_response_is_counted_when_dropped(workspace):
    """A model with a calibrated response, set by hand on the module's
    calibration, which keeps none: `--drop-colour-model` counts the camera
    and leaves the identity response. The summary's line of a calibrated
    response is tested from a report above, and keeping a response from
    photographs is tested in the core, on synthetic tiles, so no calibration
    runs here that keeps one."""
    workspace_dir, _ = workspace
    calibrated = SfmrReconstruction.load(workspace_dir / "calibrated.sfmr")
    before = calibrated.colour_model
    model = {k: np.array(before[k]) for k in COLUMNS}
    model["calibration"] = before["calibration"]
    model["camera_response_q2"][0] = -1.765
    model["camera_response_covered_levels"][0] = 236.0
    model["camera_response_status"][0] = 1
    calibrated.clone_with_changes(colour_model=model).save(
        str(workspace_dir / "with_response.sfmr"), operation="test"
    )

    dropped = _xform(
        workspace_dir,
        "with_response.sfmr",
        "response_dropped.sfmr",
        "--drop-colour-model",
    )
    assert dropped.exit_code == 0, dropped.output
    curves = int(model["camera_vignetting_rgb_r2_r4_r6"].any())
    assert (
        f"  Dropped the colour model: 17 of 17 images were calibrated, {curves} of "
        "1 camera had a vignetting curve and 1 had a calibrated response\n"
    ) in dropped.output
    out = SfmrReconstruction.load(workspace_dir / "response_dropped.sfmr").colour_model
    assert out["camera_response_status"].tolist() == [0]
    assert out["camera_response_q2"].tolist() == [0.0]


def test_images_are_not_calibrated_on_their_own_without_a_joint_calibration(
    workspace,
):
    workspace_dir, _ = workspace
    refusal = SfmrReconstruction.load(
        workspace_dir / "ground_truth.sfmr"
    ).calibrate_uncalibrated_images_refusal
    assert refusal
    result = _xform(
        workspace_dir,
        "ground_truth.sfmr",
        "refused.sfmr",
        "--calibrate-colour-model=images=uncalibrated",
    )
    assert result.exit_code == 1
    assert f"Error: --calibrate-colour-model: {refusal}" in result.output
    assert not (workspace_dir / "refused.sfmr").exists()


def test_a_sift_files_reconstruction_is_refused(seoul_bull_sfmr_only):
    """A sift_files reconstruction has no patch to render a view on."""
    output = seoul_bull_sfmr_only.with_name("calibrated.sfmr")
    result = CliRunner().invoke(
        main,
        ["xform", str(seoul_bull_sfmr_only), str(output), "--calibrate-colour-model"],
    )
    assert result.exit_code == 2
    assert (
        "Calibrate colour model (every image) requires an embedded_patches "
        "reconstruction"
    ) in result.output
    assert not output.exists()


def test_dropping_the_colour_model_leaves_the_identity_model(workspace):
    workspace_dir, _ = workspace
    result = _xform(
        workspace_dir, "calibrated.sfmr", "dropped.sfmr", "--drop-colour-model"
    )
    assert result.exit_code == 0, result.output
    _, dropped = SfmrReconstruction.load(
        workspace_dir / "calibrated.sfmr"
    ).drop_colour_model()
    assert (
        "  Dropped the colour model: 17 of 17 images were calibrated, "
        f"{dropped['cameras_with_vignetting']} of 1 camera had a vignetting curve "
        "and 0 had a calibrated response\n"
    ) in result.output
    dropped = SfmrReconstruction.load(workspace_dir / "dropped.sfmr")
    assert dropped.colour_model_is_identity
    assert dropped.colour_model["calibration"] is None
    again = _xform(workspace_dir, "dropped.sfmr", "again.sfmr", "--drop-colour-model")
    assert again.exit_code == 0, again.output
    assert "  No colour model to drop\n" in again.output


def test_the_help_lists_both_steps():
    result = CliRunner().invoke(main, ["xform", "--help"])
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert (
        "--calibrate-colour-model TEXT Calibrate the colour model from the "
        "reconstruction's own tracks:"
    ) in text
    assert ("--drop-colour-model Reset the colour model to the identity model:") in text
    assert "--calibrate-colour-model [images=WHICH] Calibrate the colour model" in text
