# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm xform --fill-surface-gaps``: the parsing, the summary, the JSON
report, the refusals and a command that gives the option twice. See
``specs/cli/reconstruction/xform/fill-surface-gaps-command.md``.

The runs are on a copy of the seoul_bull ground truth and its photographs
under a temporary directory. The step is what is tested here, so the patches
get their surfaces as ``test_fill_surface_gaps_rust_bindings.py`` gives them,
the cheapest way that yields fill-ins: the ground truth is put in patch
surfaces and every finite point's flat square is marked measured, which reads
no photograph. A pass over it costs under a second.
"""

import json
import re
import shutil
import threading

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool._progress import _StageEcho
from sfmtool.cli import main
from sfmtool.patches import ImagePyramidSet
from sfmtool.progress import Event
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import FillSurfaceGapsTransform
from sfmtool.xform._arg_parser import parse_transform_args
from sfmtool.xform._fill_surface_gaps import _summary

from ..conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

# ── The option's value ──────────────────────────────────────────────────────


def test_the_keys_reach_the_step():
    (step,) = parse_transform_args(
        [
            "--fill-surface-gaps",
            "keypoint_sigma_px=0.05,noise_bar_sigmas=2,max_size_ratio=1.2,"
            "min_separation=1.6,max_separation=2.5,min_shared_share=0.6,"
            "max_slope_difference=0.3,min_views=4,min_included_share=0.7,"
            "settled_half_extents=0.02,max_fits=5,report=out/fill-ins.json",
        ]
    )
    assert isinstance(step, FillSurfaceGapsTransform)
    assert step.options == {
        "keypoint_sigma_px": 0.05,
        "noise_bar_sigmas": 2.0,
        "max_size_ratio": 1.2,
        "min_separation": 1.6,
        "max_separation": 2.5,
        "min_shared_share": 0.6,
        "max_slope_difference": 0.3,
        "min_views": 4,
        "min_included_share": 0.7,
        "settled_half_extents": 0.02,
        "max_fits": 5,
    }
    assert isinstance(step.options["min_views"], int)
    assert isinstance(step.options["max_fits"], int)
    assert step.report.as_posix() == "out/fill-ins.json"
    assert step.description() == (
        "Fill surface gaps (keypoint_sigma_px=0.05, noise_bar_sigmas=2.0, "
        "max_size_ratio=1.2, min_separation=1.6, max_separation=2.5, "
        "min_shared_share=0.6, max_slope_difference=0.3, min_views=4, "
        "min_included_share=0.7, settled_half_extents=0.02, max_fits=5)"
    )
    # A bare option leaves every default to the binding and writes no report.
    (bare,) = parse_transform_args(["--fill-surface-gaps"])
    assert bare.options == {}
    assert bare.report is None
    assert bare.description() == "Fill surface gaps"


def test_the_colour_reading_is_a_key_of_its_own():
    """``colour_reading`` is a boolean, kept only where given."""
    (on,) = parse_transform_args(["--fill-surface-gaps", "colour_reading=on"])
    assert on.options == {"colour_reading": True}
    assert on.description() == "Fill surface gaps (colour_reading=True)"
    (off,) = parse_transform_args(["--fill-surface-gaps", "colour_reading=off"])
    assert off.options == {"colour_reading": False}
    with pytest.raises(click.UsageError, match="is not a valid boolean"):
        parse_transform_args(["--fill-surface-gaps", "colour_reading=maybe"])


def test_the_option_given_twice_is_two_steps():
    first, second = parse_transform_args(
        ["--fill-surface-gaps", "--fill-surface-gaps", "min_views=4"]
    )
    assert isinstance(first, FillSurfaceGapsTransform)
    assert isinstance(second, FillSurfaceGapsTransform)
    assert first.options == {}
    assert second.options == {"min_views": 4}


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("sigma=1", "Unknown --fill-surface-gaps key 'sigma'"),
        ("min_views", "expected key=value"),
        (
            "keypoint_sigma_px=small",
            "Invalid value for --fill-surface-gaps key 'keypoint_sigma_px'",
        ),
        ("min_views=2.5", "Invalid value for --fill-surface-gaps key 'min_views'"),
        ("max_fits=3,max_fits=4", "Duplicate --fill-surface-gaps key 'max_fits'"),
        ("min_views=-1", "min_views must not be negative, got -1"),
        ("max_fits=-2", "max_fits must not be negative, got -2"),
        ("report=", "report needs a path"),
    ],
)
def test_a_bad_value_is_a_usage_error(value, message):
    with pytest.raises(click.UsageError, match=message):
        parse_transform_args(["--fill-surface-gaps", value])


# ── The summary lines ───────────────────────────────────────────────────────


def _report(**counts) -> dict:
    report = {
        "points_at_infinity": 0,
        "unmeasured_points": 0,
        "refusals": {
            "dissimilar_size": 0,
            "too_close": 0,
            "too_few_shared_images": 0,
            "too_few_edge_texels": 0,
            "depth_edge": 0,
            "crease": 0,
            "covered": 0,
            "next_to_site": 0,
        },
        "drops": {
            "step": 0,
            "no_finite_position": 0,
            "not_converged": 0,
            "too_few_views": 0,
            "not_localizable": 0,
            "mask_too_small": 0,
            "moved_off_site": 0,
        },
    }
    for name, count in counts.items():
        for group in (report, report["refusals"], report["drops"]):
            if name in group:
                group[name] = count
    return report


def test_summary_lists_the_non_zero_counts_by_reason():
    lines = _summary(
        _report(
            too_close=141,
            depth_edge=145,
            next_to_site=3,
            not_converged=2,
            mask_too_small=6,
            points_at_infinity=14,
            unmeasured_points=27,
        )
    )
    assert lines == [
        "  Pairs refused: 141 too close, 145 depth edge, 3 next to site",
        "  Sites dropped: 2 not converged, 6 mask too small",
        "  Points that are no neighbour: 14 at infinity, "
        "27 with no measured patch surface",
    ]


def test_summary_leaves_out_a_line_with_nothing_to_count():
    assert _summary(_report()) == []
    assert _summary(_report(crease=1)) == ["  Pairs refused: 1 crease"]
    assert _summary(_report(too_few_views=1)) == ["  Sites dropped: 1 too few views"]
    assert _summary(_report(unmeasured_points=5)) == [
        "  Points that are no neighbour: 5 with no measured patch surface"
    ]


# ── Runs of the command ─────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A workspace with the seoul_bull photographs, the ground truth as
    ``ground_truth.sfmr`` and, as ``surfaced.sfmr``, the ground truth in patch
    surfaces with the flat square of every finite point that has a patch
    marked measured."""
    workspace_dir = tmp_path_factory.mktemp("fill_surface_gaps")
    marker = SEOUL_BULL_DIR / ".sfm-workspace.json"
    shutil.copy(marker, workspace_dir / marker.name)
    for image in SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"):
        shutil.copy(image, workspace_dir / image.name)
    shutil.copy(SEOUL_BULL_GROUND_TRUTH, workspace_dir / "ground_truth.sfmr")

    recon = SfmrReconstruction.load(workspace_dir / "ground_truth.sfmr")
    recon = recon.to_patch_surfaces()
    status = np.asarray(recon.patch_surface_status).copy()
    codes = np.asarray(recon.patch_height_codes_y_x)
    has_patch = (codes != -128).any(axis=(1, 2))
    status[has_patch & ~np.asarray(recon.point_is_at_infinity)] = 1
    recon.clone_with_changes(
        patch_height_codes_y_x=codes.copy(),
        patch_visibility_y_x_bits=np.asarray(recon.patch_visibility_y_x_bits).copy(),
        patch_surface_status=status,
    ).save(workspace_dir / "surfaced.sfmr", operation="xform_test")
    return workspace_dir


def _xform(workspace, source, output, *steps):
    return CliRunner().invoke(
        main, ["xform", str(workspace / source), str(workspace / output), *steps]
    )


@pytest.fixture(scope="module")
def two_passes(workspace):
    """One command that gives the option twice, each with its own report:
    the command's result, the two reports and the output."""
    reports = [workspace / "reports" / f"pass_{i}.json" for i in (1, 2)]
    result = _xform(
        workspace,
        "surfaced.sfmr",
        "two_passes.sfmr",
        "--fill-surface-gaps",
        f"report={reports[0]}",
        f"--fill-surface-gaps=report={reports[1]}",
    )
    assert result.exit_code == 0, result.output
    first, second = (json.loads(path.read_text(encoding="utf-8")) for path in reports)
    out = SfmrReconstruction.load(workspace / "two_passes.sfmr")
    return result.output, first, second, out


def _points(report):
    return [s["point"] for s in report["sites"] if s["outcome"] == "accepted"]


def test_each_pass_adds_its_fill_ins_after_the_points(workspace, two_passes):
    _, first, second, out = two_passes
    source = SfmrReconstruction.load(workspace / "surfaced.sfmr")
    n = source.point_count
    assert first["accepted"] >= 1, first["drops"]
    assert second["accepted"] >= 1, second["drops"]
    # The first pass's fill-ins follow the input's points and the second
    # pass's follow those, so the second pass ran on the first one's answer.
    assert _points(first) == list(range(n, n + first["accepted"]))
    assert _points(second) == list(
        range(n + first["accepted"], n + first["accepted"] + second["accepted"])
    )
    assert out.point_count == n + first["accepted"] + second["accepted"]
    assert out.patch_surface_status is not None
    assert (np.asarray(out.patch_surface_status)[n:] == 1).all()
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw)[:n], np.asarray(source.positions_xyzw)
    )


def test_a_second_pass_fills_no_gap_the_first_filled(two_passes):
    _, first, second, _ = two_passes
    filled = {
        tuple(s["neighbours"]) for s in first["sites"] if s["outcome"] == "accepted"
    }
    assert filled.isdisjoint(tuple(s["neighbours"]) for s in second["sites"])
    assert second["refusals"]["covered"] >= len(filled)
    # A pair of the second pass has a fill-in of the first as a neighbour.
    first_fill_ins = set(_points(first))
    assert any(first_fill_ins & set(s["neighbours"]) for s in second["sites"])


def _agreeing_with_both(report, bar):
    return sum(
        all(side is not None and abs(side["z"]) <= bar for side in s["agreement"])
        for s in report["sites"]
        if s["outcome"] == "accepted"
    )


def test_the_command_prints_each_pass_and_its_summary(two_passes):
    output, first, second, _ = two_passes
    lines = output.splitlines()
    starts = [lines.index(f"  [{i}/2] Fill surface gaps") for i in (1, 2)]
    passes = [lines[starts[0] : starts[1]], lines[starts[1] :]]
    for i, (printed, report) in enumerate(zip(passes, (first, second)), 1):
        # The stages, each with the line that says it ended.
        stages = [line for line in printed if line.endswith("...")]
        assert stages == ["  find sites...", "  measure fill-ins...", "  write back..."]
        done = [i for i, line in enumerate(printed) if line.startswith("    ...done (")]
        assert len(done) == 3
        # After the last stage: the run's own message, then the counts by
        # reason, each line of them from the report the pass wrote.
        summary = printed[done[-1] + 1 :]
        assert summary[0] == (
            f"  {report['accepted']} fill-ins written at {len(report['sites'])} "
            f"sites of {report['candidate_pairs']} pairs; "
            f"{_agreeing_with_both(report, 3.0)} agree with both neighbours "
            "within 3 sigma"
        )
        expected = _summary(report)
        assert len(expected) == 3
        assert summary[1:4] == expected
        assert re.fullmatch(
            rf"  Report of {len(report['sites'])} sites written to: .*pass_{i}\.json",
            summary[4],
        )


def test_the_report_is_the_bindings_as_json(two_passes):
    _, first, _, _ = two_passes
    assert set(first) == {
        "colour_test",
        "points_at_infinity",
        "unmeasured_points",
        "candidate_pairs",
        "refusals",
        "accepted",
        "dropped",
        "drops",
        "sites",
    }
    sites = first["sites"]
    assert first["candidate_pairs"] == sum(first["refusals"].values()) + len(sites)
    assert first["accepted"] + first["dropped"] == len(sites)
    accepted = [s for s in sites if s["outcome"] == "accepted"]
    assert len(accepted) == first["accepted"]
    for site in accepted:
        assert len(site["neighbours"]) == 2
        assert len(site["centre"]) == 3
        assert len(site["agreement"]) == 2
        z = [abs(side["z"]) for side in site["agreement"] if side is not None]
        assert site["worst_abs_z"] == (max(z) if z else None)
    dropped = [s for s in sites if s["outcome"] != "accepted"]
    assert dropped and all(s["reason"] for s in dropped)


def test_a_setting_reaches_the_run_and_no_report_is_written_unasked(workspace, capsys):
    """A keypoint noise a thousandth of the default leaves no site, so the
    pass writes no fill-in; and a step given no ``report`` writes none."""
    recon = SfmrReconstruction.load(workspace / "surfaced.sfmr")
    before = sorted(p.name for p in workspace.rglob("*.json"))
    out = FillSurfaceGapsTransform(keypoint_sigma_px=1e-4).apply(recon)
    printed = capsys.readouterr().out
    assert out.point_count == recon.point_count
    assert re.search(r"^  0 fill-ins written at 0 sites of \d+ pairs; ", printed, re.M)
    assert "Sites dropped" not in printed
    assert "Report of" not in printed
    assert sorted(p.name for p in workspace.rglob("*.json")) == before


def test_the_colour_reading_reaches_the_run(workspace, capsys):
    """Over the surfaced ground truth with its colour model calibrated,
    ``colour_reading=True`` has the masked-plane normal read the fill-ins by
    colour, which measures other fill-ins than the default."""
    recon = SfmrReconstruction.load(workspace / "surfaced.sfmr")
    calibrated, _ = recon.calibrate_colour_model(ImagePyramidSet.read(recon))
    # The pairs within two half-extents, about half of them, are enough.
    off = FillSurfaceGapsTransform(max_separation=2.0).apply(calibrated)
    on = FillSurfaceGapsTransform(max_separation=2.0, colour_reading=True).apply(
        calibrated
    )
    capsys.readouterr()
    first = recon.point_count
    assert off.point_count > first and on.point_count > first
    added = min(off.point_count, on.point_count) - first
    assert not np.array_equal(
        np.asarray(off.normals)[first : first + added],
        np.asarray(on.normals)[first : first + added],
    )


# ── Refusals ────────────────────────────────────────────────────────────────


def test_a_reconstruction_without_patch_surfaces_is_refused(workspace):
    result = _xform(
        workspace, "ground_truth.sfmr", "no_surfaces.sfmr", "--fill-surface-gaps"
    )
    assert result.exit_code == 1
    assert (
        "Error: --fill-surface-gaps: the reconstruction holds no patch surface; "
        "run `sfm xform --to-patch-surfaces --refine-normals` first"
    ) in result.output
    assert "find sites" not in result.output
    assert not (workspace / "no_surfaces.sfmr").exists()


def test_a_setting_the_operation_refuses_fails_with_its_message(workspace):
    result = _xform(
        workspace,
        "surfaced.sfmr",
        "refused.sfmr",
        "--fill-surface-gaps",
        f"max_separation=1,report={workspace / 'refused.json'}",
    )
    assert result.exit_code == 1
    assert (
        "Error: --fill-surface-gaps: max_separation is 1, and it must be "
        "min_separation or more"
    ) in result.output
    assert not (workspace / "refused.sfmr").exists()
    assert not (workspace / "refused.json").exists()


@pytest.mark.parametrize(
    "setting", ["max_fits=5000000000", "min_views=99999999999999999999999"]
)
def test_a_count_too_large_for_the_binding_fails_with_the_options_name(
    workspace, setting
):
    result = _xform(
        workspace, "surfaced.sfmr", "too_large.sfmr", "--fill-surface-gaps", setting
    )
    assert result.exit_code == 1
    assert "Error: --fill-surface-gaps: " in result.output
    assert "find sites" not in result.output
    assert not (workspace / "too_large.sfmr").exists()


def test_a_bad_key_is_refused_before_loading(workspace):
    result = _xform(
        workspace, "surfaced.sfmr", "bad_key.sfmr", "--fill-surface-gaps", "sigma=1"
    )
    assert result.exit_code == 2
    assert "Unknown --fill-surface-gaps key 'sigma'" in result.output
    assert "Loading reconstruction" not in result.output
    assert not (workspace / "bad_key.sfmr").exists()


def test_a_sift_files_reconstruction_is_refused(seoul_bull_sfmr_only):
    output = seoul_bull_sfmr_only.with_name("filled.sfmr")
    result = CliRunner().invoke(
        main, ["xform", str(seoul_bull_sfmr_only), str(output), "--fill-surface-gaps"]
    )
    assert result.exit_code == 2
    assert (
        "Fill surface gaps requires an embedded_patches reconstruction" in result.output
    )
    assert not output.exists()


# ── Ctrl-C ──────────────────────────────────────────────────────────────────


def test_an_interrupt_during_a_stage_stops_the_command(workspace, monkeypatch):
    """A ``KeyboardInterrupt`` raised while the run is in its second stage,
    as Python's SIGINT handler raises it, ends the command: nothing is
    written, and the thread that echoes the stage's count, which the run then
    reports no end of, is stopped."""
    echo_event = _StageEcho.__call__

    def interrupt_in_the_second_stage(self, event):
        echo_event(self, event)
        if isinstance(event, Event.Enter) and event.phase == "measure fill-ins":
            raise KeyboardInterrupt

    monkeypatch.setattr(_StageEcho, "__call__", interrupt_in_the_second_stage)
    threads_before = set(threading.enumerate())
    result = _xform(
        workspace,
        "surfaced.sfmr",
        "interrupted.sfmr",
        "--fill-surface-gaps",
        f"report={workspace / 'interrupted.json'}",
    )
    assert result.exit_code == 1
    assert "  measure fill-ins..." in result.output
    assert "Aborted!" in result.output
    assert "fill-ins written" not in result.output
    assert not (workspace / "interrupted.sfmr").exists()
    assert not (workspace / "interrupted.json").exists()
    assert [t for t in threading.enumerate() if t not in threads_before] == []
