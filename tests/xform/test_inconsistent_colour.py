# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfm xform --clear-inconsistent-colour`, end to end.

The runs are on the demo scene written as a workspace in a temporary
directory, its colour model calibrated once for the module by `sfm xform
--calibrate-colour-model`. What the step decides is tested in Rust and
through the binding (`tests/rust_bindings/reconstruction/
test_inconsistent_colour_rust_bindings.py`); these tests check the option,
the summary and the refusals. See
`specs/cli/reconstruction/xform/clear-inconsistent-colour-command.md`.
"""

import re

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.reconstruction import DemoScene, SfmrReconstruction
from sfmtool.xform._arg_parser import parse_clear_inconsistent_colour_params
from sfmtool.xform._inconsistent_colour import _summary


def _xform(workspace, source, output, *steps):
    return CliRunner().invoke(
        main, ["xform", str(workspace / source), str(workspace / output), *steps]
    )


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """The demo scene written as a workspace, ``demo.sfmr`` at its root, and
    ``calibrated.sfmr`` beside it, its colour model calibrated."""
    workspace_dir = tmp_path_factory.mktemp("inconsistent_colour") / "demo"
    DemoScene.render().write_workspace(workspace_dir)
    result = _xform(
        workspace_dir, "demo.sfmr", "calibrated.sfmr", "--calibrate-colour-model"
    )
    assert result.exit_code == 0, result.output
    return workspace_dir


def test_the_option_takes_the_bindings_settings():
    assert parse_clear_inconsistent_colour_params("").options == {}
    step = parse_clear_inconsistent_colour_params(
        "texel_quantile=0.99,min_null_pairs=5,sampler=bilinear"
    )
    assert step.options == {
        "texel_quantile": 0.99,
        "min_null_pairs": 5,
        "sampler": "bilinear",
    }
    term = parse_clear_inconsistent_colour_params("view_direction_term=true")
    assert term.options == {"view_direction_term": True}
    for bad, match in (
        ("bar=3", "Unknown --clear-inconsistent-colour key 'bar'"),
        ("texel_quantile", "expected key=value"),
        ("min_null_pairs=1.5", "is not a valid int"),
        ("min_null_pairs=-1", "must not be negative"),
        ("view_direction_term=maybe", "view_direction_term"),
        ("view_quantile=0.9,view_quantile=0.8", "Duplicate"),
    ):
        with pytest.raises(click.UsageError, match=match):
            parse_clear_inconsistent_colour_params(bad)


def test_the_step_runs_end_to_end_and_its_summary_states_the_report(workspace):
    result = _xform(
        workspace,
        "calibrated.sfmr",
        "cleared.sfmr",
        "--clear-inconsistent-colour",
        "pair_max_angle_deg=180,pair_max_scale_ratio=1e6,min_null_pairs=1",
    )
    assert result.exit_code == 0, result.output
    output = result.output
    for stage in ("read noise floors", "read null views", "judge views"):
        assert stage in output
    calibrated = SfmrReconstruction.load(workspace / "calibrated.sfmr")
    cleared = SfmrReconstruction.load(workspace / "cleared.sfmr")
    # The summary's figures are those of the binding's own report of the
    # same run.
    images = list(DemoScene.render().photographs)
    expected, report = calibrated.clear_inconsistent_colour(
        images, pair_max_angle_deg=180, pair_max_scale_ratio=1e6, min_null_pairs=1
    )
    for line in _summary(report, calibrated.observation_count):
        assert line in output, line
    bar = re.search(r"Bar ([0-9.]+), minimum region (\d+) texels?, read from", output)
    assert float(bar[1]) == pytest.approx(report["bar"], abs=0.005)
    assert int(bar[2]) == report["min_region_texels"]
    assert "near-identical pair" in output
    judged = re.search(r"Judged (\d+) of (\d+) views: (\d+) clean", output)
    assert int(judged[1]) == report["counts"]["judged"]
    assert int(judged[2]) == calibrated.observation_count
    assert int(judged[3]) == report["counts"]["clean"]
    # The file written is the binding's result: its observations, and the
    # reference views the step chose again for the points whose reference
    # view was flagged.
    retired = int(
        (
            report["observation_decisions"] == report["decision_names"].index("retired")
        ).sum()
    )
    assert cleared.observation_count == calibrated.observation_count - retired
    assert cleared.point_count == calibrated.point_count - len(report["dropped_points"])
    changed = report["reference_change_points"]
    assert len(changed) > 0
    assert (cleared.reference_observations == expected.reference_observations).all()
    assert (
        cleared.reference_observations[changed]
        != calibrated.reference_observations[changed]
    ).all()


def test_the_summary_states_each_part_of_a_report():
    counts = {
        "judged": 10,
        "clean": 6,
        "kept_whole": 3,
        "retired": 1,
        "flagged": 4,
        "not_judged": {
            "image_not_calibrated": 3,
            "no_photograph": 0,
            "no_patch": 0,
            "point_constrained": 1,
            "too_few_calibrated_views": 0,
            "no_texel_read": 0,
        },
        "not_judged_total": 4,
        "brighter": 2,
        "darker": 1,
        "chroma": 1,
    }
    report = {
        "bar": 12.3456,
        "min_region_texels": 7,
        "null": "near_identical_pairs",
        "null_pair_count": 120,
        "null_view_count": 240,
        "noise_floors_fitted": True,
        "view_direction_term": None,
        "counts": counts,
        "reference_outcome_names": [
            "replaced_by_unflagged",
            "replaced_by_least_flagged",
            "replaced_by_not_judged",
            "kept",
            "no_reference",
        ],
        "reference_change_outcomes": np.array([0, 0, 3], np.uint8),
        "dropped_points": np.array([4], np.uint32),
        "remade": "cleared",
        "changed": True,
    }
    assert _summary(report, 14) == [
        "  Bar 12.35, minimum region 7 texels, read from 240 null views of 120 "
        "near-identical pairs; noise floors fitted",
        "  Judged 10 of 14 views: 6 clean, 3 kept whole, 1 retired",
        "  Flagged 4 views: 2 brighter, 1 darker, 1 mostly chroma",
        "  Not judged: 4 views (image not calibrated 3, point held or ranged 1)",
        "  Reference view flagged: 3 points (replaced by a view with no flagged "
        "texel 2, kept 1)",
        "  Dropped 1 point left with fewer than two observations",
        "  Stored bitmaps dropped, and the readings of the points given another "
        "reference view cleared: an image has no photograph",
    ]
    # A run with the view-direction term on says what it read of it.
    term = {
        "point_count": 1,
        "coefficient_spread_stops": 0.4123,
        "leftover_common_stops": 0.10063,
    }
    assert _summary(dict(report, view_direction_term=term), 14)[1] == (
        "  View-direction term at 1 point: coefficients spread by 0.41 stops, "
        "common leftover 0.101 stops"
    )
    none = {
        "point_count": 0,
        "coefficient_spread_stops": 0.0,
        "leftover_common_stops": 0.17,
    }
    assert _summary(dict(report, view_direction_term=none), 14)[1] == (
        "  View-direction term at no point"
    )
    # A report with nothing flagged, its bars read from every view.
    quiet = dict(
        report,
        null="all_views",
        null_pair_count=1,
        null_view_count=1,
        noise_floors_fitted=False,
        counts=dict(
            counts,
            clean=10,
            kept_whole=0,
            retired=0,
            flagged=0,
            not_judged={k: 0 for k in counts["not_judged"]},
            not_judged_total=0,
        ),
        reference_change_outcomes=np.array([], np.uint8),
        dropped_points=np.array([], np.uint32),
        remade="nothing_to_remake",
        changed=False,
    )
    assert _summary(quiet, 10) == [
        "  Bar 12.35, minimum region 7 texels, read from 1 view against their "
        "consensus, with 1 near-identical pair, too few to read them from; "
        "noise floors not fitted, too few compared texels",
        "  Judged 10 of 10 views: 10 clean, 0 kept whole, 0 retired",
        "  Nothing changed",
    ]


def test_a_colour_model_with_no_calibrated_image_is_refused(workspace):
    result = _xform(
        workspace, "demo.sfmr", "refused.sfmr", "--clear-inconsistent-colour"
    )
    assert result.exit_code == 1
    refusal = SfmrReconstruction.load(
        workspace / "demo.sfmr"
    ).clear_inconsistent_colour_refusal
    assert "no calibrated image" in refusal
    assert f"Error: {refusal}" in result.output
    assert not (workspace / "refused.sfmr").exists()


def test_the_refusal_comes_before_the_photographs_are_read(tmp_path):
    # A workspace whose photographs are gone: the refusal, not the missing
    # photograph, is the error.
    workspace_dir = tmp_path / "demo"
    DemoScene.render().write_workspace(workspace_dir)
    for photograph in (workspace_dir / "images").iterdir():
        photograph.unlink()
    result = _xform(
        workspace_dir, "demo.sfmr", "refused.sfmr", "--clear-inconsistent-colour"
    )
    assert result.exit_code == 1
    assert "Error: clear inconsistent colour: " in result.output
    assert "no calibrated image" in result.output


def test_a_setting_out_of_range_is_refused_by_the_binding(workspace):
    result = _xform(
        workspace,
        "calibrated.sfmr",
        "refused.sfmr",
        "--clear-inconsistent-colour",
        "texel_quantile=1.5",
    )
    assert result.exit_code == 1
    assert (
        "Error: clear inconsistent colour: texel_quantile must be in (0, 1), got 1.5"
        in result.output
    )
    assert not (workspace / "refused.sfmr").exists()


def test_the_help_lists_the_step():
    result = CliRunner().invoke(main, ["xform", "--help"])
    assert result.exit_code == 0
    assert "--clear-inconsistent-colour [PARAMS]" in result.output
