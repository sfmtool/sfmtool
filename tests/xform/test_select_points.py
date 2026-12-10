# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm xform --select-points``: the parsing, the refusals and a run on the
seoul_bull ground truth. See
``specs/cli/reconstruction/xform/select-points-command.md``."""

import re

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
        ("0", "COUNT must be >= 1, got 0"),
        ("-5", "COUNT must be >= 1, got -5"),
        ("5,per_image=0", "per_image must be >= 1, got 0"),
        ("5,min_per_image=-1", "min_per_image must be >= 0, got -1"),
        ("5,seed=-1", "seed must be >= 0, got -1"),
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
    assert "at most 80 observations per image, at least 25 per image" in (result.output)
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


def test_a_cap_alone_below_the_default_floor_lowers_the_floor(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    """``per_image=10`` with no ``min_per_image`` runs, and tops images up to
    the cap rather than failing on the default floor of 20."""
    out_path = tmp_path / "subset.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--select-points",
            "5,per_image=10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        "Select 5 points in random order (seed 0), at most 10 observations per image\n"
    ) in result.output
    subset = SfmrReconstruction.load(out_path)
    per_image = np.bincount(subset.track_image_indexes, minlength=subset.image_count)
    assert per_image.max() == 10
    for_coverage = re.search(r"\((\d+) for image coverage", result.output)
    assert int(for_coverage.group(1)) > 0


def test_a_floor_above_the_cap_fails_naming_both(
    seoul_bull_ground_truth_sfmr, tmp_path
):
    out_path = tmp_path / "subset.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_ground_truth_sfmr),
            str(out_path),
            "--select-points",
            "50,per_image=10,min_per_image=30",
        ],
    )
    assert result.exit_code != 0
    assert "the minimum of 30 observations per image is above the cap of 10" in (
        result.output
    )
    assert not out_path.exists()


def test_a_large_top_up_share_warns(seoul_bull_ground_truth_sfmr, capsys):
    """A cap of 30 on the 17-image seoul_bull ground truth leaves most of the
    kept points to the per-image top-up; with no floor there is no top-up and
    no warning."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    SelectPointsFilter(30).apply(recon)
    assert "were taken to give images their minimum observations" in (
        capsys.readouterr().out
    )
    SelectPointsFilter(30, min_per_image=0).apply(recon)
    assert "Warning" not in capsys.readouterr().out
