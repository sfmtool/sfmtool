# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm xform --select-points``: the parsing, the refusals and a run on the
seoul_bull ground truth. See
``specs/cli/reconstruction/xform/select-points-command.md``."""

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import SelectPointsFilter
from sfmtool.xform._arg_parser import parse_transform_args


def test_the_keys_reach_the_step():
    (step,) = parse_transform_args(
        ["--select-points", "500,per_image=100,min_per_image=30,order=spread,seed=3"]
    )
    assert isinstance(step, SelectPointsFilter)
    assert (step.count, step.per_image, step.min_per_image) == (500, 100, 30)
    assert (step.order, step.seed) == ("spread", 3)
    (bare,) = parse_transform_args(["--select-points=40"])
    assert (bare.count, bare.per_image, bare.min_per_image) == (40, None, None)
    assert (bare.order, bare.seed) == ("random", 0)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("many", "COUNT 'many' is not an integer"),
        ("5,order=rank", "'rank' is not random or spread"),
        ("5,colour=1", "Unknown --select-points key 'colour'"),
        ("5,per_image=lots", "Invalid value for --select-points key 'per_image'"),
    ],
)
def test_a_bad_value_is_a_usage_error(value, message):
    with pytest.raises(click.UsageError, match=message):
        parse_transform_args(["--select-points", value])


def test_the_command_writes_the_subset(seoul_bull_ground_truth_sfmr, tmp_path):
    source = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    out_path = tmp_path / "subset.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--select-points",
            "300,per_image=80,min_per_image=25,order=spread,seed=2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Kept " in result.output and "eligible points" in result.output
    subset = SfmrReconstruction.load(out_path)
    expected = source.select_point_subset(
        300,
        max_observations_per_image=80,
        min_observations_per_image=25,
        order="spread",
        seed=2,
    )
    assert subset.point_count == expected["points_kept"]
    assert subset.observation_count == expected["observations_kept"]
    per_image = np.bincount(subset.track_image_indexes, minlength=subset.image_count)
    assert per_image.max() <= 80 and per_image.min() >= 25


def test_a_zero_count_fails_naming_the_cap(seoul_bull_ground_truth_sfmr, tmp_path):
    out_path = tmp_path / "subset.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--select-points",
            "0",
        ],
    )
    assert result.exit_code != 0
    assert "the point cap is zero" in result.output
    assert not out_path.exists()
