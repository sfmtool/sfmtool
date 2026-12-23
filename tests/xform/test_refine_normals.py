# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``--refine-normals`` xform operation.

Covers the option's value (an op and its settings), the summary lines of the
steps, and runs over points of the seoul_bull ground truth and an ``embedded_patches`` conversion of the
seoul_bull workspace: finite points' normals turn, no position or keypoint
moves, points at infinity are untouched, and bitmaps are rendered again only
where the reconstruction stores them. See
specs/cli/reconstruction/xform/refine-normals-command.md.
"""

import faulthandler
import io
import re
import signal
import threading
from contextlib import contextmanager, redirect_stdout
from unittest.mock import patch

import click
import numpy as np
import pytest
from _pytest.faulthandler import fault_handler_stderr_fd_key
from click.testing import CliRunner

from sfmtool.bench import NORMAL_OPS, normal_op_help, parse_normal_text
from sfmtool.cli import main
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import AddPatchBitmapsTransform, RefineNormalsTransform
from sfmtool.xform._arg_parser import parse_refine_normals_params
from sfmtool.xform import _refine_normals
from sfmtool.xform._refine_normals import _summary

from ..conftest import SEOUL_BULL_GROUND_TRUTH, SEOUL_BULL_POINT_STEP, every_nth_point


# ── The option's value ──────────────────────────────────────────────────────


@pytest.mark.parametrize("param", ["", ",", " , ", "masked_plane_normal"])
def test_parse_without_keys_is_the_masked_plane(param):
    transform = parse_refine_normals_params(param)
    assert isinstance(transform, RefineNormalsTransform)
    assert transform.normal == parse_normal_text("masked_plane_normal")
    assert transform.description() == "Refine normals (masked_plane_normal)"


@pytest.mark.parametrize("op", NORMAL_OPS)
def test_parse_op(op):
    transform = parse_refine_normals_params(f"{op},")
    assert transform.normal["op"] == op
    assert transform.description() == f"Refine normals ({op})"


@pytest.mark.parametrize(
    "param, on",
    [
        ("colour_reading=on", True),
        ("colour_reading=off", False),
        ("masked_plane_normal,colour_reading=yes", True),
        (" colour_reading=1", True),
    ],
)
def test_parse_colour_reading(param, on):
    """A key with no op in front is the default op's."""
    transform = parse_refine_normals_params(param)
    assert transform.normal["op"] == "masked_plane_normal"
    assert transform.normal["params"]["colour_reading"] is on
    key = param.strip().removeprefix("masked_plane_normal,")
    assert transform.description() == f"Refine normals (masked_plane_normal,{key})"


def test_parse_nested_settings():
    transform = parse_refine_normals_params(
        "grown_plane_normal,weak_turn_deg=20,fit.localize.resolution=32"
    )
    assert transform.normal == {
        "op": "grown_plane_normal",
        "params": {"weak_turn_deg": 20.0, "fit": {"localize": {"resolution": 32}}},
    }


@pytest.mark.parametrize(
    "param, says",
    [
        *(
            (old, f'unknown op "{old}"')
            for old in ("masked_plane", "grown_plane", "pairwise_flow")
        ),
        ("method=grown_plane", "`method`: unknown key; the keys here are"),
        ("resolution=32", "`resolution`: unknown key; the keys here are"),
        ("grown_plane_normal,fit.localize.size=3", "`fit.localize.size`: unknown key"),
        ("grown_plane_normal,colour_reading=on", "`colour_reading`: unknown key"),
        ("colour_reading=maybe", "`colour_reading`: expected on or off"),
        ("colour_reading=on,colour_reading=off", "`colour_reading`: given twice"),
        ("colour_reading=on,rounds", "`rounds`: no value"),
        ("finite_difference_normal,pieces=9", "`pieces`: 9 is outside the range"),
    ],
)
def test_a_value_it_cannot_take_is_a_usage_error_naming_the_key(param, says):
    with pytest.raises(click.UsageError) as raised:
        parse_refine_normals_params(param)
    message = str(raised.value)
    assert message.startswith("Invalid value for --refine-normals: ")
    assert says in message
    assert "--op-help OP" in message
    if "unknown op" in says:
        assert all(op in message for op in NORMAL_OPS)
    if says.endswith("the keys here are"):
        assert "`colour_reading`" in message


def test_cli_old_method_is_rejected_before_loading(seoul_bull_workspace):
    output_sfmr = seoul_bull_workspace.with_name("rejected_op.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_workspace),
            str(output_sfmr),
            "--to-embedded-patches",
            "--refine-normals",
            "pairwise_flow",
        ],
    )
    assert result.exit_code == 2
    assert 'unknown op "pairwise_flow"' in result.output
    assert "Loading reconstruction" not in result.output
    assert not output_sfmr.exists()


def test_cli_op_help_prints_an_ops_settings_and_exits():
    """``--op-help`` needs no paths, and the command's own help names it and
    says what every op is good for."""
    shown = CliRunner().invoke(main, ["xform", "--op-help", "grown_plane_normal"])
    assert shown.exit_code == 0, shown.output
    assert shown.output == normal_op_help("grown_plane_normal")
    assert "\nweak_turn_deg=" in shown.output
    assert "\nfit.localize.resolution=24  (" in shown.output

    refused = CliRunner().invoke(main, ["xform", "--op-help", "grown_plane"])
    assert refused.exit_code == 2
    assert 'unknown op "grown_plane"' in refused.output

    text = CliRunner().invoke(main, ["xform", "--help"]).output
    assert "--op-help OP" in text
    # The help is wrapped to the terminal, also after a hyphen, so it is
    # compared without its white space.
    letters = "".join(text.split())
    for paragraph in normal_op_help().split("\n\n"):
        assert "".join(paragraph.split()) in letters


# ── The summary line ────────────────────────────────────────────────────────


def _report(**counts) -> dict:
    report = {
        "read": 0,
        "turned": 0,
        "unchanged": 0,
        "low_confidence": 0,
        "none_joined": 0,
        "weak_turn": 0,
        "single_pair": 0,
        "undetermined": 0,
        "unstable": 0,
        "grown_plane_only": 0,
        "no_masked_fit": 0,
        "measured_surfaces": 0,
        "discarded_surfaces": 0,
        "kept": 0,
        "at_infinity": 0,
        "not_asked": 0,
        "median_turn_deg": None,
        "mean_agreement": None,
        "points": [],
    }
    report.update(counts)
    return report


def test_summary_reports_counts_median_turn_and_mean_agreement():
    line = _summary(
        _report(
            read=266,
            turned=258,
            low_confidence=168,
            none_joined=2,
            weak_turn=6,
            at_infinity=14,
            median_turn_deg=17.04,
            mean_agreement=0.8376,
        ),
        "grown_plane_normal",
    )
    assert line == (
        "  Turned 258 of 266 normals (median turn 17.0°, mean agreement 0.84; "
        "168 low-confidence); left unchanged: 2 no view joined, "
        "6 large turn on weak evidence, 0 refused or with no bitmap; "
        "14 at infinity skipped"
    )


def test_summary_says_n_a_for_a_turned_run_with_no_agreement():
    # A run whose turned points have no agreement reports it as None, not NaN.
    line = _summary(
        _report(read=2, turned=2, median_turn_deg=4.0, mean_agreement=None),
        "grown_plane_normal",
    )
    assert line == (
        "  Turned 2 of 2 normals (median turn 4.0°, mean agreement n/a; "
        "0 low-confidence); left unchanged: 0 no view joined, "
        "0 large turn on weak evidence, 0 refused or with no bitmap"
    )


def test_summary_with_nothing_turned_has_no_median_or_agreement():
    line = _summary(_report(read=3, none_joined=3), "grown_plane_normal")
    assert line == (
        "  Turned 0 of 3 normals; left unchanged: 3 no view joined, "
        "0 large turn on weak evidence, 0 refused or with no bitmap"
    )


def test_summary_counts_the_measured_surfaces_discarded():
    line = _summary(
        _report(
            read=5,
            turned=3,
            none_joined=2,
            discarded_surfaces=4,
            at_infinity=1,
            median_turn_deg=5.0,
            mean_agreement=0.9,
        ),
        "grown_plane_normal",
    )
    assert line == (
        "  Turned 3 of 5 normals (median turn 5.0°, mean agreement 0.90; "
        "0 low-confidence); left unchanged: 2 no view joined, "
        "0 large turn on weak evidence, 0 refused or with no bitmap; "
        "4 measured patch surfaces discarded; 1 at infinity skipped"
    )
    one = _summary(
        _report(read=1, turned=1, median_turn_deg=2.0, discarded_surfaces=1),
        "grown_plane_normal",
    )
    assert one.endswith("; 1 measured patch surface discarded")


def test_pairwise_flow_summary_reports_its_own_outcomes():
    line = _summary(
        _report(
            read=40,
            turned=30,
            single_pair=4,
            undetermined=6,
            unstable=3,
            kept=1,
            at_infinity=2,
            median_turn_deg=8.24,
            # The grown plane's figures, which the pairwise line leaves out.
            low_confidence=7,
            none_joined=8,
            weak_turn=9,
            mean_agreement=0.5,
        ),
        "pairwise_flow_normal",
    )
    assert line == (
        "  Turned 30 of 40 normals (median turn 8.2°; 4 from a single pair); "
        "left unchanged: 6 undetermined, 3 unstable, "
        "1 refused or with no bitmap; 2 at infinity skipped"
    )


def test_pairwise_flow_summary_with_nothing_turned_has_no_median():
    line = _summary(_report(read=2, undetermined=2), "pairwise_flow_normal")
    assert line == (
        "  Turned 0 of 2 normals; left unchanged: 2 undetermined, 0 unstable, "
        "0 refused or with no bitmap"
    )


def test_masked_plane_summary_reports_its_own_outcomes():
    line = _summary(
        _report(
            read=20,
            turned=17,
            grown_plane_only=2,
            no_masked_fit=1,
            kept=2,
            median_turn_deg=3.26,
            # Other steps' figures, which the masked-plane line leaves out.
            low_confidence=7,
            none_joined=8,
            undetermined=6,
        ),
        "masked_plane_normal",
    )
    # A reconstruction that holds no patch surface reports none.
    assert line == (
        "  Turned 17 of 20 normals (median turn 3.3°; 2 with no masked fit); "
        "left unchanged: 1 with no plane found, 2 refused or with no bitmap"
    )
    # One that holds patch surfaces reports each turned point's.
    line = _summary(
        _report(
            read=20,
            turned=17,
            grown_plane_only=2,
            measured_surfaces=14,
            no_masked_fit=1,
            kept=2,
            median_turn_deg=3.26,
            points=[{"index": 0, "outcome": "turned", "surface": "measured"}],
        ),
        "masked_plane_normal",
    )
    assert line == (
        "  Turned 17 of 20 normals (median turn 3.3°; 2 with no masked fit; "
        "14 with a measured patch surface); "
        "left unchanged: 1 with no plane found, 2 refused or with no bitmap"
    )
    # Points read by colour, which only the colour reading reads, are
    # counted where there are any.
    read = {"outcome": "turned", "surface": "measured", "read_by_colour": True}
    line = _summary(
        _report(
            read=20,
            turned=17,
            grown_plane_only=2,
            measured_surfaces=14,
            no_masked_fit=1,
            kept=2,
            median_turn_deg=3.26,
            points=[{"index": 0, **read}, {"index": 1, **read}],
        ),
        "masked_plane_normal",
    )
    assert line == (
        "  Turned 17 of 20 normals (median turn 3.3°; 2 with no masked fit; "
        "14 with a measured patch surface; 2 read by colour); "
        "left unchanged: 1 with no plane found, 2 refused or with no bitmap"
    )


@pytest.mark.parametrize(
    "op, reasons",
    [
        ("grid_plane_normal", "2 undetermined, 3 unstable, "),
        # It turns every point it does not refuse.
        ("finite_difference_normal", ""),
    ],
)
def test_the_piece_and_cell_steps_report_their_counts(op, reasons):
    line = _summary(
        _report(
            read=10,
            turned=4,
            undetermined=2,
            unstable=3,
            kept=1,
            median_turn_deg=2.04,
        ),
        op,
    )
    assert line == (
        "  Turned 4 of 10 normals (median turn 2.0°); "
        f"left unchanged: {reasons}1 refused or with no bitmap"
    )


# ── Runs over real reconstructions ──────────────────────────────────────────


@pytest.fixture(scope="module")
def ground_truth_refined():
    """Every eighth point of the seoul_bull ground truth
    (``SEOUL_BULL_POINT_STEP``; embedded patches, 35 points, 3 of them at
    infinity), read in place and never written, the transform's output with
    the grown-plane normal, the cheapest step, and what the run printed. The
    transform refines each point on its own, so the sample's points get the
    answers a run over all 280 gives them, at about an eighth of the cost."""
    recon = every_nth_point(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), SEOUL_BULL_POINT_STEP
    )
    printed = io.StringIO()
    with redirect_stdout(printed):
        out = RefineNormalsTransform("grown_plane_normal").apply(recon)
    return recon, out, printed.getvalue()


def test_refine_normals_turns_finite_normals_and_moves_nothing(ground_truth_refined):
    recon, out, _ = ground_truth_refined
    assert out.point_count == recon.point_count
    assert out.observation_count == recon.observation_count
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(recon.positions_xyzw)
    )
    np.testing.assert_array_equal(
        np.asarray(out.keypoints_xy), np.asarray(recon.keypoints_xy)
    )
    np.testing.assert_array_equal(
        np.asarray(out.track_image_indexes), np.asarray(recon.track_image_indexes)
    )

    finite = ~np.asarray(recon.point_is_at_infinity, dtype=bool)
    before = np.asarray(recon.normals)[finite]
    after = np.asarray(out.normals)[finite]
    turned = (after != before).any(axis=1)
    # Most finite points are turned (31 of the sample's 32, 263 of the ground
    # truth's 266).
    assert turned.mean() > 0.8
    cos_turn = np.clip((after[turned] * before[turned]).sum(axis=1), -1.0, 1.0)
    assert np.degrees(np.arccos(cos_turn)).max() > 5.0


def test_refine_normals_leaves_points_at_infinity_untouched(ground_truth_refined):
    recon, out, _ = ground_truth_refined
    at_infinity = np.asarray(recon.point_is_at_infinity, dtype=bool)
    assert at_infinity.any()
    np.testing.assert_array_equal(
        np.asarray(out.normals)[at_infinity], np.asarray(recon.normals)[at_infinity]
    )
    np.testing.assert_array_equal(
        np.asarray(out.colors)[at_infinity], np.asarray(recon.colors)[at_infinity]
    )


def test_the_colour_reading_reaches_the_masked_plane_normal(capsys):
    """``colour_reading=on`` reaches the binding: over every eighth point of
    the seoul_bull ground truth with its colour model calibrated, the
    masked-plane normal reads the points by ZNCC without it and by colour
    with it, and the summary counts them."""
    recon = every_nth_point(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), SEOUL_BULL_POINT_STEP
    )
    images = ImagePyramidSet.read(recon)
    calibrated, _ = recon.calibrate_colour_model(images)
    off = RefineNormalsTransform().apply(calibrated)
    printed = capsys.readouterr().out
    assert "read by colour" not in printed
    on = RefineNormalsTransform("colour_reading=on").apply(calibrated)
    printed = capsys.readouterr().out
    assert re.search(r"; \d+ read by colour\)", printed), printed
    assert not np.array_equal(np.asarray(off.normals), np.asarray(on.normals))


def test_refine_normals_prints_its_summary(ground_truth_refined):
    _, _, out = ground_truth_refined
    assert "Refining the normals of 35 points across 17 images" in out
    assert "  Turned " in out
    assert "median turn" in out
    assert "mean agreement" in out
    assert "3 at infinity skipped" in out


# Point 24 of the ground truth, which the pairwise-flow normal turns in about
# a second of one thread, and point 86, which is at infinity. Point 24 is far
# from the step's bars: its sigma is 1.0 degree against a bar of 10, and it
# stays turned when any one bar is tightened: sigma to 3 degrees, mean
# chi-squared to 0.7 (from 2), agreement to 1 sigma and 1.5 degrees (from 3
# and 5), or the angle from the mean viewing direction to 55 degrees (from
# 80).
_PAIRWISE_FLOW_POINTS = [24, 86]


def test_pairwise_flow_turns_finite_normals_and_skips_infinity(capsys):
    """``pairwise_flow_normal`` reaches the binding: on point 24 of the
    ground truth, and point 86, which is at infinity, the run writes a normal
    other than the grown plane's, moves no point, leaves the point at
    infinity alone and prints the pairwise-flow summary. The pairwise-flow
    normal costs seconds of one thread per point, so the run reads one finite
    point, which it turns."""
    ground_truth = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    mask = np.zeros(ground_truth.point_count, dtype=bool)
    mask[_PAIRWISE_FLOW_POINTS] = True
    recon = ground_truth.filter_points_by_mask(mask)
    at_infinity = np.asarray(recon.point_is_at_infinity, dtype=bool)
    assert at_infinity.sum() == 1

    out = RefineNormalsTransform("pairwise_flow_normal").apply(recon)
    printed = capsys.readouterr().out
    grown = RefineNormalsTransform("grown_plane_normal").apply(recon)

    assert "Refining the normals of 2 points across 17 images" in printed
    assert "  Turned 1 of 1 normals" in printed
    assert "  Turned " in printed
    assert "from a single pair" in printed
    assert " undetermined, " in printed
    assert " unstable, " in printed
    assert "mean agreement" not in printed
    assert "no view joined" not in printed
    assert "1 at infinity skipped" in printed

    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(recon.positions_xyzw)
    )
    np.testing.assert_array_equal(
        np.asarray(out.keypoints_xy), np.asarray(recon.keypoints_xy)
    )
    before = np.asarray(recon.normals)
    after = np.asarray(out.normals)
    np.testing.assert_array_equal(after[at_infinity], before[at_infinity])
    assert (after[~at_infinity] != before[~at_infinity]).any(axis=1).any()
    assert not np.array_equal(after, np.asarray(grown.normals))


def _embedded(workspace) -> SfmrReconstruction:
    return SfmrReconstruction.load(workspace).to_embedded_patches(
        normal="mean_viewing", extent_value=5.0
    )


def test_refine_normals_renders_bitmaps_only_where_stored(seoul_bull_normals_refined):
    """A value with no bitmaps gets none; one that stores them has the
    rewritten points' bitmaps rendered again and every other row kept."""
    recon, refined = seoul_bull_normals_refined
    assert recon.patch_bitmaps is None
    assert refined.patch_bitmaps is None

    # Bitmaps at R = 12 rather than the default 24: the refinement runs at the
    # value's patch resolution, so this pass costs about a third as much, and
    # it still rewrites most points. The fixture's point at infinity is one it
    # does not rewrite.
    with_bitmaps = AddPatchBitmapsTransform(resolution=12).apply(recon)
    out = RefineNormalsTransform().apply(with_bitmaps)
    before = np.asarray(with_bitmaps.patch_bitmaps)
    after = np.asarray(out.patch_bitmaps)
    assert after.shape == before.shape
    rewritten = (np.asarray(out.normals) != np.asarray(with_bitmaps.normals)).any(
        axis=1
    )
    assert rewritten.any() and not rewritten.all()
    np.testing.assert_array_equal(after[~rewritten], before[~rewritten])
    assert (after[rewritten] != before[rewritten]).any(axis=(1, 2, 3)).mean() > 0.9


def test_missing_image_is_hard_error(seoul_bull_workspace):
    recon = _embedded(seoul_bull_workspace)
    from pathlib import Path

    (Path(recon.workspace_dir) / recon.image_names[0]).unlink()
    with pytest.raises(FileNotFoundError):
        RefineNormalsTransform().apply(recon)


def test_cli_refine_normals(seoul_bull_workspace):
    """``--to-embedded-patches --refine-normals`` writes turned normals with
    the masked-plane normal, the default, and prints its summary. It reads
    every eighth point of the workspace's reconstruction, saved beside it."""
    input_sfmr = seoul_bull_workspace.with_name("subset.sfmr")
    every_nth_point(
        SfmrReconstruction.load(seoul_bull_workspace), SEOUL_BULL_POINT_STEP
    ).save(str(input_sfmr), operation="test subset")
    output_sfmr = input_sfmr.with_name("refined.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(input_sfmr),
            str(output_sfmr),
            "--to-embedded-patches",
            "--refine-normals",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Refine normals (masked_plane_normal)" in result.output
    assert "with no plane found" in result.output
    assert "mean agreement" not in result.output

    converted = _embedded(input_sfmr)
    refined = SfmrReconstruction.load(output_sfmr)
    assert refined.point_count == converted.point_count
    assert not np.array_equal(
        np.asarray(converted.normals), np.asarray(refined.normals)
    )


def test_cli_refine_normals_bare_before_other_option(seoul_bull_workspace):
    """A bare --refine-normals followed by another option leaves that option
    intact. The refinement is stubbed: this checks the option reading."""
    input_sfmr = seoul_bull_workspace
    output_sfmr = input_sfmr.with_name("refined_bare.sfmr")
    args = [
        "xform",
        str(input_sfmr),
        str(output_sfmr),
        "--to-embedded-patches",
        "--refine-normals",
        "--scale",
        "2.0",
    ]
    captured: list[RefineNormalsTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(RefineNormalsTransform, "apply", _stub_apply):
        result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    original = SfmrReconstruction.load(input_sfmr)
    refined = SfmrReconstruction.load(output_sfmr)
    np.testing.assert_allclose(
        np.asarray(refined.positions), np.asarray(original.positions) * 2.0, rtol=1e-5
    )


def test_the_run_counts_every_point_on_its_progress():
    """The transform hands the binding the ``Progress`` its poller echoes,
    whose count of points climbs to every point, the one at infinity
    included."""
    recon = every_nth_point(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), 70, keep=[86]
    )
    progresses = []
    poll = _refine_normals._poll_count

    @contextmanager
    def _recording(log, total, **kwargs):
        assert total == recon.point_count
        assert kwargs == {"unit": "points"}
        with poll(log, total, **kwargs) as progress:
            progresses.append(progress)
            yield progress

    with patch.object(_refine_normals, "_poll_count", _recording):
        RefineNormalsTransform().apply(recon)
    assert len(progresses) == 1
    count = progresses[0].collected().count()
    assert (count.done, count.total, count.unit) == (
        recon.point_count,
        recon.point_count,
        "points",
    )


# The points the Ctrl-C test refines: point 86 of the ground truth is at
# infinity, so it is skipped and counted at once, and point 116 is finite,
# its pairwise-flow step taking 0.8 s on a 32-thread machine and 2.8 s on one
# thread. Its step gains less from more threads than most points' do, so it
# is long beside the binding's 50 ms between signal checks on any machine
# while a run that ignores Ctrl-C still ends in seconds.
_CTRL_C_POINTS = [86, 116]

# Well above the Ctrl-C test's time, 0.1 s on a 32-thread machine with one
# thread or all; a run that does not return has the test process ended then.
_CTRL_C_TIME_LIMIT_S = 120


def test_cli_ctrl_c_stops_a_pairwise_flow_run_and_writes_nothing(
    tmp_path, pytestconfig
):
    """Ctrl-C part way through ``--refine-normals pairwise_flow_normal``
    stops the run before it has counted every point, and the command aborts
    without writing.

    The ground truth is read in place, cut to points 86 and 116; the output
    would go to a temporary folder. SIGINT is raised once the run has counted
    a point. That is point 86, skipped as a point at infinity, since on one
    worker the points are taken in order and on more they start together. So
    the binding's next check for signals, at most 50 ms later, finds SIGINT
    while point 116's step, 0.8 s even on 32 threads, still runs: the
    interrupt lands inside the binding with point 116 still to count.

    A run that ignored Ctrl-C would count both points in seconds and fail the
    count's assertion. One that never returned is ended by faulthandler,
    which prints every thread's stack, since the binding runs Python's signal
    handlers only on the main thread, so the command cannot run on a thread
    the test waits for."""
    output_sfmr = tmp_path / "interrupted.sfmr"
    poll = _refine_normals._poll_count
    apply = RefineNormalsTransform.apply

    def _apply_to_the_points(self, recon, cache=None):
        mask = np.zeros(recon.point_count, dtype=bool)
        mask[_CTRL_C_POINTS] = True
        return apply(self, recon.filter_points_by_mask(mask), cache=cache)

    finished = threading.Event()

    def _interrupt_once_counting(progress):
        # No time limit: the run counts point 86 as soon as it starts, and
        # the test process has its own.
        while not finished.wait(0.001):
            if progress.collected().count() is not None:
                signal.raise_signal(signal.SIGINT)
                return

    threads = []
    progresses = []

    @contextmanager
    def _interrupting(log, total, **kwargs):
        with poll(log, total, **kwargs) as progress:
            progresses.append((progress, total))
            thread = threading.Thread(target=_interrupt_once_counting, args=(progress,))
            threads.append(thread)
            thread.start()
            yield progress

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    faulthandler.dump_traceback_later(
        _CTRL_C_TIME_LIMIT_S,
        exit=True,
        # The stderr pytest's own faulthandler writes to, not the captured one.
        file=pytestconfig.stash[fault_handler_stderr_fd_key],
    )
    try:
        with (
            patch.object(RefineNormalsTransform, "apply", _apply_to_the_points),
            patch.object(_refine_normals, "_poll_count", _interrupting),
        ):
            result = CliRunner().invoke(
                main,
                [
                    "xform",
                    str(SEOUL_BULL_GROUND_TRUTH),
                    str(output_sfmr),
                    "--refine-normals",
                    "pairwise_flow_normal",
                ],
            )
    finally:
        faulthandler.cancel_dump_traceback_later()
        finished.set()
        for thread in threads:
            thread.join()
        signal.signal(signal.SIGINT, previous)

    assert len(threads) == 1
    # Stopped inside the binding, not after a whole run: a KeyboardInterrupt
    # raised only once the binding returned would abort the command too.
    [(progress, total)] = progresses
    assert total == len(_CTRL_C_POINTS)
    assert progress.collected().count().done < total
    assert result.exit_code == 1, result.output
    assert "Aborted!" in result.output
    assert "Turned " not in result.output
    assert not output_sfmr.exists()


def test_cli_refine_normals_op_reaches_the_transform(seoul_bull_workspace):
    """``--refine-normals pairwise_flow_normal`` builds a pairwise-flow step,
    separated or joined. The refinement is stubbed: this checks the option
    reading."""
    output_sfmr = seoul_bull_workspace.with_name("refined_op.sfmr")
    captured: list[RefineNormalsTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(RefineNormalsTransform, "apply", _stub_apply):
        result = CliRunner().invoke(
            main,
            [
                "xform",
                str(seoul_bull_workspace),
                str(output_sfmr),
                "--to-embedded-patches",
                "--refine-normals",
                "pairwise_flow_normal",
                "--refine-normals=pairwise_flow_normal,rounds=2",
                "--refine-normals",
            ],
        )

    assert result.exit_code == 0, result.output
    assert [t.normal["op"] for t in captured] == [
        "pairwise_flow_normal",
        "pairwise_flow_normal",
        "masked_plane_normal",
    ]
    assert captured[1].normal["params"]["rounds"] == 2
    assert "Refine normals (pairwise_flow_normal)" in result.output


def test_refine_normals_rejects_sift_files(seoul_bull_workspace):
    """A sift_files input is refused before any image is read, with a pointer
    to the conversion."""
    output_sfmr = seoul_bull_workspace.with_name("rejected.sfmr")
    result = CliRunner().invoke(
        main, ["xform", str(seoul_bull_workspace), str(output_sfmr), "--refine-normals"]
    )
    assert result.exit_code != 0
    assert "embedded_patches" in result.output
    assert not output_sfmr.exists()


def test_refine_normals_rejects_wrong_chain_order(seoul_bull_workspace):
    """The gate checks the reconstruction as it stands at the step, so
    ``--refine-normals`` before ``--to-embedded-patches`` is refused."""
    output_sfmr = seoul_bull_workspace.with_name("wrong_order.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(seoul_bull_workspace),
            str(output_sfmr),
            "--refine-normals",
            "--to-embedded-patches",
        ],
    )
    assert result.exit_code != 0
    assert "embedded_patches" in result.output
    assert not output_sfmr.exists()
