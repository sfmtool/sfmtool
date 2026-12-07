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
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.xform import PruneCoveredObservationsTransform
from sfmtool.xform._arg_parser import parse_transform_args


def test_the_keys_reach_the_step():
    (step,) = parse_transform_args(
        [
            "--prune-covered-observations",
            "footprint_fraction=0.333,ratio=1.5,min_fine_radius_px=2,min_observations=3",
        ]
    )
    assert isinstance(step, PruneCoveredObservationsTransform)
    assert step.options == {
        "footprint_fraction": 0.333,
        "ratio": 1.5,
        "min_fine_radius_px": 2.0,
        "min_observations": 3,
    }
    # A bare option leaves every default to the binding.
    (bare,) = parse_transform_args(["--prune-covered-observations"])
    assert bare.options == {}
    assert bare.description() == "Prune covered observations"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("radius=1", "Unknown --prune-covered-observations key 'radius'"),
        ("ratio", "expected key=value"),
        ("ratio=lots", "Invalid value for --prune-covered-observations key 'ratio'"),
        ("ratio=2,ratio=3", "Duplicate --prune-covered-observations key 'ratio'"),
        ("min_observations=-1", "min_observations must not be negative, got -1"),
    ],
)
def test_a_bad_value_is_a_usage_error(value, message):
    with pytest.raises(click.UsageError, match=message):
        parse_transform_args(["--prune-covered-observations", value])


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
    _, report = EditedReconstruction(source).prune_covered_observations(
        footprint_fraction=2.0, ratio=1.5
    )
    assert report["observations_after"] < report["observations_before"]
    assert report["points_after"] < report["points_before"]
    retired = report["observations_before"] - report["observations_after"]
    dropped = report["points_before"] - report["points_after"]
    assert (
        f"Retired {retired} of {report['observations_before']} observations "
        f"and dropped {dropped} of {report['points_before']} points"
    ) in result.output
    pruned = SfmrReconstruction.load(out_path)
    assert pruned.point_count == report["points_after"]
    assert pruned.observation_count == report["observations_after"]
    assert pruned.observation_counts.min() >= 2
    # Nothing moves: every kept point is one of the input's, where it was.
    point_map = report["map"]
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
            "the minimum observations a point keeps must be at least 1, and 0 "
            "would keep points with no observation",
        ),
    ],
)
def test_a_refused_value_fails_with_the_operations_message(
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
    assert result.exit_code != 0
    assert f"Error: {message}" in result.output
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
    assert result.exit_code != 0
    assert "patch frame" in result.output
    assert not out_path.exists()
