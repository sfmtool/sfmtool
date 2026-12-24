# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``--expand-track-views`` xform operation.

Covers the option's value (the op's settings in the text form), the summary
line, and runs of the command on six points of the seoul_bull ground truth
with one observation taken out of three of the tracks: the step adds
observations and prints how many, the output's counts are the report's, no
observation the input had is gone or moved, and the step is in the output's
metadata. See specs/cli/reconstruction/xform/expand-track-views-command.md.
"""

import io
import re
from contextlib import redirect_stdout
from unittest.mock import patch

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.bench import expand_track_views_help, parse_expand_track_views_text
from sfmtool.cli import main
from sfmtool.fileio import read_sfmr_metadata
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import ExpandTrackViewsTransform
from sfmtool.xform._arg_parser import (
    parse_expand_track_views_params,
    parse_transform_args,
)
from sfmtool.xform._expand_track_views import _summary

from ..conftest import SEOUL_BULL_GROUND_TRUTH, with_shortened_tracks


# ── The option's value ──────────────────────────────────────────────────────


@pytest.mark.parametrize("param", ["", ",", " , "])
def test_parse_without_keys_is_the_defaults(param):
    transform = parse_expand_track_views_params(param)
    assert isinstance(transform, ExpandTrackViewsTransform)
    assert transform.params == parse_expand_track_views_text("")
    assert transform.params["geometry"] == {"enabled": True, "min_relative_zncc": 0.7}
    assert transform.description() == "Expand track views"


def test_parse_a_setting():
    transform = parse_expand_track_views_params(" geometry.min_relative_zncc=0.5,")
    assert transform.params["geometry"]["min_relative_zncc"] == 0.5
    assert transform.description() == (
        "Expand track views (geometry.min_relative_zncc=0.5)"
    )


def test_the_option_is_read_bare_separated_and_joined():
    transforms = parse_transform_args(
        [
            "--expand-track-views",
            "--expand-track-views",
            "geometry.min_relative_zncc=0.5",
            "--expand-track-views=geometry.min_relative_zncc=0.25",
            "--expand-track-views",
            "--drop-thumbnails",
        ]
    )
    assert [type(t) for t in transforms[:4]] == [ExpandTrackViewsTransform] * 4
    assert [t.params["geometry"]["min_relative_zncc"] for t in transforms[:4]] == [
        0.7,
        0.5,
        0.25,
        0.7,
    ]
    assert len(transforms) == 5


@pytest.mark.parametrize(
    "param, says",
    [
        ("geometry.enabled=off", "`geometry.enabled`: no source of views"),
        ("geometry.min_relative_zncc=1.5", "`geometry.min_relative_zncc`: 1.5 is"),
        ("geometry.min_relative_zncc=high", "`geometry.min_relative_zncc`: "),
        ("geometry.radius=2", "`geometry.radius`: unknown key; the keys here are"),
        ("min_relative_zncc=0.5", "`min_relative_zncc`: unknown key"),
        ("geometry.enabled", "`geometry.enabled`: no value"),
        ("geometry.enabled=on,geometry.enabled=on", "`geometry.enabled`: given twice"),
    ],
)
def test_a_value_it_cannot_take_is_a_usage_error_naming_the_key(param, says):
    with pytest.raises(click.UsageError) as raised:
        parse_expand_track_views_params(param)
    message = str(raised.value)
    assert message.startswith("Invalid value for --expand-track-views: ")
    assert says in message
    assert "--op-help expand_all_track_views" in message


def test_cli_op_help_prints_the_ops_settings_and_exits():
    """``--op-help expand_all_track_views`` needs no paths, and the command's
    own help names the option, its op and a setting to copy."""
    shown = CliRunner().invoke(main, ["xform", "--op-help", "expand_all_track_views"])
    assert shown.exit_code == 0, shown.output
    assert shown.output == expand_track_views_help()
    assert "\ngeometry.min_relative_zncc=0.7  (" in shown.output

    refused = CliRunner().invoke(main, ["xform", "--op-help", "expand_track_views"])
    assert refused.exit_code == 2
    assert 'unknown op "expand_track_views"' in refused.output
    assert "expand_all_track_views is the op of --expand-track-views" in "".join(
        refused.output.replace("\n", " ")
    )

    text = CliRunner().invoke(main, ["xform", "--help"]).output
    assert "--expand-track-views [KEY=VALUE][,KEY=VALUE]..." in text
    assert "--op-help expand_all_track_views" in " ".join(text.split())
    # What a person copies is printed whole on one line.
    assert "'geometry.min_relative_zncc=0.5'" in text


# ── The summary line ────────────────────────────────────────────────────────


def _report(**counts) -> dict:
    report = {
        "points": [],
        "searched": 0,
        "expanded": 0,
        "candidates": 0,
        "added": 0,
        "skipped": {
            "no_observations": 0,
            "no_patch_frame": 0,
            "search_refused": 0,
            "evaluation_refused": 0,
            "observation_turned_out": 0,
            "no_bitmap": 0,
            "commit_refused": 0,
        },
    }
    report["skipped"].update(counts.pop("skipped", {}))
    report.update(counts)
    return report


def test_summary_reports_the_totals():
    line = _summary(_report(searched=6, expanded=3, candidates=7, added=4))
    assert line == "  Added 4 observations to 3 of 6 points (7 candidates)"


def test_summary_counts_the_skipped_points_by_reason():
    line = _summary(
        _report(
            searched=5,
            expanded=1,
            candidates=2,
            added=1,
            skipped={"no_patch_frame": 2, "observation_turned_out": 1},
        )
    )
    assert line == (
        "  Added 1 observations to 1 of 5 points (2 candidates); "
        "skipped: 2 no patch frame, 1 observation turned out"
    )


# ── Runs on the ground truth ────────────────────────────────────────────────


def _observations(recon, point):
    """Each observation of ``point``: its image and its keypoint."""
    rows = np.flatnonzero(np.asarray(recon.track_point_indexes) == point)
    images = np.asarray(recon.track_image_indexes)[rows]
    keypoints = np.asarray(recon.keypoints_xy)[rows]
    return [(int(i), tuple(k.tolist())) for i, k in zip(images, keypoints)]


def test_the_transform_adds_observations_and_prints_its_summary():
    """Read in place from the checked-in ground truth, never written."""
    recon, _ = with_shortened_tracks(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    )
    printed = io.StringIO()
    with redirect_stdout(printed):
        out = ExpandTrackViewsTransform().apply(recon)
    text = printed.getvalue()
    assert "Expanding the track views of 6 points across 17 images..." in text
    found = re.search(
        r"Added (\d+) observations to (\d+) of 6 points \((\d+) candidates\)\n", text
    )
    assert found, text
    added, expanded, candidates = map(int, found.groups())
    assert 1 <= expanded <= added <= candidates
    assert out.observation_count == recon.observation_count + added
    grew = 0
    for point in range(recon.point_count):
        before = _observations(recon, point)
        after = _observations(out, point)
        assert [o for o in after if o in before] == before
        grew += len(after) > len(before)
    assert grew == expanded


def test_the_transforms_setting_reaches_the_run():
    """At a bar of 1 no image reaches the whole of a track's self-agreement
    on these points, so the run the transform starts adds nothing, where the
    default bar adds observations."""
    recon, _ = with_shortened_tracks(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    )
    printed = io.StringIO()
    with redirect_stdout(printed):
        out = ExpandTrackViewsTransform("geometry.min_relative_zncc=1").apply(recon)
    assert "Added 0 observations to 0 of 6 points" in printed.getvalue()
    assert out.observation_count == recon.observation_count


def test_cli_expand_track_views(seoul_bull_ground_truth_sfmr):
    """The command writes the longer tracks, prints the summary, and records
    the step with its setting in the output's metadata."""
    recon, _ = with_shortened_tracks(
        SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    )
    input_sfmr = seoul_bull_ground_truth_sfmr.with_name("shortened.sfmr")
    recon.save(str(input_sfmr), operation="test subset")
    output_sfmr = input_sfmr.with_name("expanded.sfmr")
    result = CliRunner().invoke(
        main,
        [
            "xform",
            str(input_sfmr),
            str(output_sfmr),
            "--expand-track-views",
            "geometry.min_relative_zncc=0.6",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Expand track views (geometry.min_relative_zncc=0.6)" in result.output
    found = re.search(r"Added (\d+) observations to (\d+) of 6 points", result.output)
    assert found, result.output
    added = int(found.group(1))
    assert added >= 1

    before = SfmrReconstruction.load(input_sfmr)
    after = SfmrReconstruction.load(output_sfmr)
    assert after.point_count == before.point_count
    assert after.observation_count == before.observation_count + added
    for point in range(before.point_count):
        had = _observations(before, point)
        assert [o for o in _observations(after, point) if o in had] == had
    np.testing.assert_array_equal(
        np.asarray(after.positions_xyzw), np.asarray(before.positions_xyzw)
    )
    assert read_sfmr_metadata(output_sfmr)["tool_options"]["transforms"] == [
        "Expand track views (geometry.min_relative_zncc=0.6)"
    ]


def test_cli_a_bad_setting_is_rejected_before_loading(seoul_bull_ground_truth_sfmr):
    output_sfmr = seoul_bull_ground_truth_sfmr.with_name("rejected.sfmr")
    for value, says in [
        ("geometry.enabled=off", "`geometry.enabled`: no source of views"),
        ("geometry.min_relative_zncc=7", "`geometry.min_relative_zncc`: 7"),
    ]:
        result = CliRunner().invoke(
            main,
            [
                "xform",
                str(seoul_bull_ground_truth_sfmr),
                str(output_sfmr),
                "--expand-track-views",
                value,
            ],
        )
        assert result.exit_code == 2
        assert says in " ".join(result.output.split())
        assert "Loading reconstruction" not in result.output
        assert not output_sfmr.exists()


def test_cli_bare_before_another_option_reaches_the_transform(
    seoul_bull_ground_truth_sfmr,
):
    """A bare ``--expand-track-views`` followed by another option leaves that
    option alone. The expansion is stubbed: this checks the option reading."""
    output_sfmr = seoul_bull_ground_truth_sfmr.with_name("bare.sfmr")
    captured: list[ExpandTrackViewsTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(ExpandTrackViewsTransform, "apply", _stub_apply):
        result = CliRunner().invoke(
            main,
            [
                "xform",
                str(seoul_bull_ground_truth_sfmr),
                str(output_sfmr),
                "--expand-track-views",
                "--drop-thumbnails",
            ],
        )
    assert result.exit_code == 0, result.output
    assert [t.params["geometry"]["min_relative_zncc"] for t in captured] == [0.7]
    assert "[1/2] Expand track views" in result.output
    assert "[2/2]" in result.output


def test_expand_track_views_rejects_sift_files(seoul_bull_workspace):
    """A sift_files input is refused before any image is read, with a pointer
    to the conversion."""
    output_sfmr = seoul_bull_workspace.with_name("rejected.sfmr")
    result = CliRunner().invoke(
        main,
        ["xform", str(seoul_bull_workspace), str(output_sfmr), "--expand-track-views"],
    )
    assert result.exit_code != 0
    assert "embedded_patches" in result.output
    assert not output_sfmr.exists()
