# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm xform --prune-covered-observations``: the parsing, the refusals and a
run on the seoul_bull ground truth. See
``specs/cli/reconstruction/xform/prune-covered-observations-command.md``."""

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.ops import op_help, run
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.xform import OpTransform
from sfmtool.xform._arg_parser import parse_transform_args


def test_the_keys_reach_the_step():
    (step,) = parse_transform_args(
        [
            "--prune-covered-observations",
            "footprint_fraction=0.333,ratio=1.5,min_fine_radius_px=2,min_observations=3",
        ]
    )
    assert isinstance(step, OpTransform)
    assert step.op_id == "prune_covered_observations"
    assert step.params == {
        "footprint_fraction": 0.333,
        "ratio": 1.5,
        "min_fine_radius_px": 2.0,
        "min_observations": 3,
    }
    # In the schema's order, whichever order the option gives.
    (step,) = parse_transform_args(
        ["--prune-covered-observations", "ratio=1.5,footprint_fraction=2"]
    )
    assert step.description() == (
        "Prune covered observations (footprint_fraction=2.0, ratio=1.5)"
    )
    # A bare option leaves every default to the op.
    (bare,) = parse_transform_args(["--prune-covered-observations"])
    assert bare.params == {}
    assert bare.description() == "Prune covered observations"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("radius=1", "`radius`: unknown key"),
        ("ratio", "`ratio`: no value; a setting is written KEY=VALUE"),
        ("ratio=lots", "`ratio`: expected"),
        ("ratio=2,ratio=3", "`ratio`: given twice"),
        ("min_observations=-1", "`min_observations`: -1 is outside the range"),
    ],
)
def test_a_bad_value_is_a_usage_error(value, message):
    with pytest.raises(click.UsageError, match=message) as raised:
        parse_transform_args(["--prune-covered-observations", value])
    text = str(raised.value)
    assert text.startswith("Invalid value for --prune-covered-observations: ")
    assert "--op-help prune_covered_observations" in text


def test_op_help_prints_the_ops_settings():
    shown = CliRunner().invoke(
        main, ["xform", "--op-help", "prune_covered_observations"]
    )
    assert shown.exit_code == 0, shown.output
    assert shown.output == op_help("prune_covered_observations")
    assert "\nfootprint_fraction=1.0  (" in shown.output


def test_the_command_writes_what_the_binding_gives(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    # The defaults retire nothing on the ground truth, so widen the footprint
    # until the prune both retires observations and drops points.
    source = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    out_path = tmp_path / "pruned.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--prune-covered-observations",
            "footprint_fraction=2,ratio=1.5",
        ],
    )
    assert result.exit_code == 0, result.output
    done = run(
        "prune_covered_observations",
        EditedReconstruction(source),
        {"footprint_fraction": 2.0, "ratio": 1.5},
    )
    report = done.values
    assert report["observations_after"] < report["observations_before"]
    assert report["points_after"] < report["points_before"]
    retired = report["observations_before"] - report["observations_after"]
    dropped = report["points_before"] - report["points_after"]
    assert (
        f"  {retired} of {report['observations_before']} observations retired, "
        f"{dropped} points dropped"
    ) in result.output
    assert f"  {done.outcome}\n" in result.output
    pruned = SfmrReconstruction.load(out_path)
    assert pruned.point_count == report["points_after"]
    assert pruned.observation_count == report["observations_after"]
    assert pruned.observation_counts.min() >= 2
    # Nothing moves: every kept point is one of the input's, where it was.
    point_map = done.map
    old_of = {}
    for old in range(source.point_count):
        new = point_map.forward(old)
        if new is not None:
            old_of[new] = old
    assert sorted(old_of) == list(range(pruned.point_count))
    assert np.array_equal(
        pruned.positions_xyzw,
        source.positions_xyzw[[old_of[i] for i in range(pruned.point_count)]],
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            "footprint_fraction=0",
            "the footprint fraction must be finite and above zero, and 0 is not",
        ),
        (
            "min_observations=0",
            "`min_observations`: 0 is outside the range",
        ),
    ],
)
def test_a_refused_value_is_a_usage_error_with_the_ops_message(
    seoul_bull_ground_truth_sfmr, tmp_path, value, message
):
    out_path = tmp_path / "pruned.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--prune-covered-observations",
            value,
        ],
    )
    assert result.exit_code == 2
    assert (
        f"Error: Invalid value for --prune-covered-observations: {message}"
        in result.output
    )
    assert "Loading reconstruction" not in result.output
    assert not out_path.exists()


def test_a_reconstruction_without_patch_frames_is_refused(
    seoul_bull_sfmr_only, tmp_path
):
    source = SfmrReconstruction.load(seoul_bull_sfmr_only)
    assert source.feature_source == "sift_files"
    out_path = tmp_path / "pruned.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_sfmr_only),
            str(out_path),
            "--prune-covered-observations",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "patch frame" in result.output
    assert not out_path.exists()
