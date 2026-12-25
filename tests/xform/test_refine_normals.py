# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``--refine-normals`` xform operation.

Covers the option's value (an op and its settings), and runs over points of the
seoul_bull ground truth and an ``embedded_patches`` conversion of the
seoul_bull workspace: finite points' normals turn, no position or keypoint
moves, points at infinity are untouched, and bitmaps are rendered again only
where the reconstruction stores them. See
specs/cli/reconstruction/xform/refine-normals-command.md.
"""

import faulthandler
import io
import signal
import threading
from contextlib import contextmanager, redirect_stdout
from unittest.mock import patch

import click
import numpy as np
import pytest
from _pytest.faulthandler import fault_handler_stderr_fd_key
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.ops import op_help
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import AddPatchBitmapsTransform, OpTransform, _op
from sfmtool.xform._arg_parser import parse_transform_args

from ..conftest import SEOUL_BULL_GROUND_TRUTH, SEOUL_BULL_POINT_STEP, every_nth_point

NORMAL_OPS = ("masked_plane_normal", "grown_plane_normal", "pairwise_flow_normal")


def _refine(value=""):
    """The step ``--refine-normals`` with ``value`` is parsed to."""
    (step,) = parse_transform_args([f"--refine-normals={value}"])
    assert isinstance(step, OpTransform) and step.op_id == "refine_all_normals"
    return step


# ── The option's value ──────────────────────────────────────────────────────


@pytest.mark.parametrize("param", ["", ",", " , ", "masked_plane_normal"])
def test_parse_without_keys_is_the_masked_plane(param):
    transform = _refine(param)
    assert transform.params == {"normal": {"op": "masked_plane_normal", "params": {}}}
    assert transform.reads_photographs
    assert transform.description() == "Refine all normals (masked_plane_normal)"


@pytest.mark.parametrize("op", NORMAL_OPS)
def test_parse_op(op):
    transform = _refine(f"{op},")
    assert transform.params["normal"]["op"] == op
    assert transform.description() == f"Refine all normals ({op})"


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
    transform = _refine(param)
    assert transform.params["normal"] == {
        "op": "masked_plane_normal",
        "params": {"colour_reading": on},
    }
    assert transform.description() == (
        "Refine all normals (masked_plane_normal, "
        f"colour_reading={'on' if on else 'off'})"
    )


def test_parse_a_named_ops_setting():
    transform = _refine("grown_plane_normal,resolution=32")
    assert transform.params["normal"] == {
        "op": "grown_plane_normal",
        "params": {"resolution": 32},
    }


@pytest.mark.parametrize(
    "param, says",
    [
        *(
            (old, f'unknown op "{old}"')
            for old in ("masked_plane", "grown_plane", "pairwise_flow")
        ),
        ("method=grown_plane", "`method`: unknown key; the keys here are"),
        ("max_rounds=3", "`max_rounds`: unknown key; the keys here are"),
        ("fit.localize.resolution=32", "`fit`: unknown key"),
        ("grown_plane_normal,weak_turn_deg=20", "`weak_turn_deg`: unknown key"),
        ("grown_plane_normal,colour_reading=on", "`colour_reading`: unknown key"),
        ("colour_reading=maybe", "`colour_reading`: expected on or off"),
        ("colour_reading=on,colour_reading=off", "`colour_reading`: given twice"),
        ("colour_reading=on,resolution", "`resolution`: no value"),
        ("pairwise_flow_normal,resolution=0", "`resolution`: 0 is outside the range"),
    ],
)
def test_a_value_it_cannot_take_is_a_usage_error_naming_the_key(param, says):
    with pytest.raises(click.UsageError) as raised:
        _refine(param)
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
    assert shown.output == op_help("grown_plane_normal")
    assert "\nresolution=24  (" in shown.output

    refused = CliRunner().invoke(main, ["xform", "--op-help", "grown_plane"])
    assert refused.exit_code == 2
    assert 'unknown op "grown_plane"' in refused.output

    text = CliRunner().invoke(main, ["xform", "--help"]).output
    assert "--op-help OP" in text
    # The help is wrapped to the terminal, also after a hyphen, so it is
    # compared without its white space.
    letters = "".join(text.split())
    for paragraph in op_help("refine_all_normals", "normal").split("\n\n"):
        assert "".join(paragraph.split()) in letters
    # What a person copies is printed whole on one line.
    assert "'grown_plane_normal,resolution=32'" in text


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
        out = _refine("grown_plane_normal").apply(recon)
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


def test_the_colour_reading_reaches_the_masked_plane_normal():
    """``colour_reading=on`` reaches the binding: over every eighth point of
    the seoul_bull ground truth with its colour model calibrated, the
    masked-plane normal reads the points by ZNCC without it and by colour
    with it, and finds other normals."""
    recon = every_nth_point(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), SEOUL_BULL_POINT_STEP
    )
    images = ImagePyramidSet.read(recon)
    calibrated, _ = recon.calibrate_colour_model(images)
    off = _refine().apply(calibrated)
    on = _refine("colour_reading=on").apply(calibrated)
    assert not np.array_equal(np.asarray(off.normals), np.asarray(on.normals))


def test_refine_normals_prints_the_ops_outcome(ground_truth_refined):
    """Its last line is the sentence the op gives of its run."""
    _, _, out = ground_truth_refined
    line = out.splitlines()[-1]
    assert line.startswith("  31 of 32 finite points turned, ")
    assert "3 points at infinity skipped" in line
    assert "median turn " in line


def test_a_run_that_writes_no_point_hands_on_its_input(capsys):
    """Over two points at infinity, which the step skips."""
    ground_truth = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    mask = np.zeros(ground_truth.point_count, dtype=bool)
    mask[np.flatnonzero(ground_truth.point_is_at_infinity)[:2]] = True
    recon = ground_truth.filter_points_by_mask(mask)
    assert _refine("grown_plane_normal").apply(recon) is recon
    assert capsys.readouterr().out.splitlines()[-1] == (
        "  0 of 0 finite points turned, 2 points at infinity skipped"
    )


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
    infinity alone and prints the op's outcome. The pairwise-flow
    normal costs seconds of one thread per point, so the run reads one finite
    point, which it turns."""
    ground_truth = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    mask = np.zeros(ground_truth.point_count, dtype=bool)
    mask[_PAIRWISE_FLOW_POINTS] = True
    recon = ground_truth.filter_points_by_mask(mask)
    at_infinity = np.asarray(recon.point_is_at_infinity, dtype=bool)
    assert at_infinity.sum() == 1

    out = _refine("pairwise_flow_normal").apply(recon)
    printed = capsys.readouterr().out
    grown = _refine("grown_plane_normal").apply(recon)

    outcome = printed.splitlines()[-1]
    assert outcome.startswith("  1 of 1 finite points turned")
    assert "1 point at infinity skipped" in outcome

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
    out = _refine().apply(with_bitmaps)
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
        _refine().apply(recon)


def test_cli_refine_normals(seoul_bull_workspace):
    """``--to-embedded-patches --refine-normals`` writes turned normals with
    the masked-plane normal, the default, and prints the op's outcome. It reads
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
    assert "Refine all normals (masked_plane_normal)" in result.output
    assert " finite points turned" in result.output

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
    captured: list[OpTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(OpTransform, "apply", _stub_apply):
        result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    original = SfmrReconstruction.load(input_sfmr)
    refined = SfmrReconstruction.load(output_sfmr)
    np.testing.assert_allclose(
        np.asarray(refined.positions), np.asarray(original.positions) * 2.0, rtol=1e-5
    )


def test_the_run_counts_every_point_on_its_progress():
    """The transform hands the op the ``Progress`` its poller echoes,
    whose count of points climbs to every point, the one at infinity
    included."""
    recon = every_nth_point(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), 70, keep=[86]
    )
    progresses = []
    poll = _op._poll_counts

    @contextmanager
    def _recording(log):
        with poll(log) as progress:
            progresses.append(progress)
            yield progress

    with patch.object(_op, "_poll_counts", _recording):
        _refine().apply(recon)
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
    poll = _op._poll_counts
    apply = OpTransform.apply

    def _apply_to_the_points(self, recon, cache=None):
        mask = np.zeros(recon.point_count, dtype=bool)
        mask[_CTRL_C_POINTS] = True
        return apply(self, recon.filter_points_by_mask(mask), cache=cache)

    finished = threading.Event()

    def _interrupt_once_counting(progress):
        # No time limit: the run counts point 86 as soon as it starts, and
        # the test process has its own.
        while not finished.wait(0.001):
            count = progress.collected().count()
            if count is not None and count.unit == "points":
                signal.raise_signal(signal.SIGINT)
                return

    threads = []
    progresses = []

    @contextmanager
    def _interrupting(log):
        with poll(log) as progress:
            progresses.append(progress)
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
            patch.object(OpTransform, "apply", _apply_to_the_points),
            patch.object(_op, "_poll_counts", _interrupting),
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
    [progress] = progresses
    count = progress.collected().count()
    assert count.unit == "points"
    assert count.total == len(_CTRL_C_POINTS)
    assert count.done < count.total
    assert result.exit_code == 1, result.output
    assert "Aborted!" in result.output
    assert "finite points turned" not in result.output
    assert not output_sfmr.exists()


def test_cli_refine_normals_op_reaches_the_transform(seoul_bull_workspace):
    """``--refine-normals pairwise_flow_normal`` builds a pairwise-flow step,
    separated or joined. The refinement is stubbed: this checks the option
    reading."""
    output_sfmr = seoul_bull_workspace.with_name("refined_op.sfmr")
    captured: list[OpTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(OpTransform, "apply", _stub_apply):
        result = CliRunner().invoke(
            main,
            [
                "xform",
                str(seoul_bull_workspace),
                str(output_sfmr),
                "--to-embedded-patches",
                "--refine-normals",
                "pairwise_flow_normal",
                "--refine-normals=pairwise_flow_normal,resolution=32",
                "--refine-normals",
            ],
        )

    assert result.exit_code == 0, result.output
    assert [t.params["normal"]["op"] for t in captured] == [
        "pairwise_flow_normal",
        "pairwise_flow_normal",
        "masked_plane_normal",
    ]
    assert captured[1].params["normal"]["params"]["resolution"] == 32
    assert "Refine all normals (pairwise_flow_normal)" in result.output


def test_refine_normals_rejects_sift_files(seoul_bull_workspace):
    """A sift_files input is refused before any image is read, with a pointer
    to the conversion."""
    output_sfmr = seoul_bull_workspace.with_name("rejected.sfmr")
    result = CliRunner().invoke(
        main, ["xform", str(seoul_bull_workspace), str(output_sfmr), "--refine-normals"]
    )
    assert result.exit_code == 2, result.output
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
    assert result.exit_code == 2, result.output
    assert "embedded_patches" in result.output
    assert not output_sfmr.exists()
