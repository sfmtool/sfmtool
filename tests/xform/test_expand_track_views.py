# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``--expand-track-views`` xform operation.

Covers the option's value (the op's settings in the text form), and runs of the
command on six points of the seoul_bull ground truth with one observation taken
out of three of the tracks: the step adds observations and prints how many, the
output's counts are the report's, no observation the input had is gone or
moved, and the step is in the output's metadata. See
specs/cli/reconstruction/xform/expand-track-views-command.md.
"""

import io
import json
import re
import zipfile
from compression import zstd
from contextlib import redirect_stdout
from unittest.mock import patch

import click
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_sfmr_metadata
from sfmtool.ops import OPS, op_help, op_info
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import OpTransform
from sfmtool.xform._arg_parser import parse_transform_args

from ..conftest import (
    SEOUL_BULL_GROUND_TRUTH,
    sift_index_path,
    with_shortened_tracks,
)


def _expand(value=""):
    """The step ``--expand-track-views`` with ``value`` is parsed to."""
    (step,) = parse_transform_args([f"--expand-track-views={value}"])
    assert isinstance(step, OpTransform) and step.op_id == "expand_all_track_views"
    return step


# ── The option's value ──────────────────────────────────────────────────────


@pytest.mark.parametrize("param", ["", ",", " , "])
def test_parse_without_keys_is_the_defaults(param):
    transform = _expand(param)
    assert transform.params == {}
    assert transform.takes_workspace_cache
    assert op_info(transform.op_id)["defaults"] == {
        "geometry": {
            "enabled": True,
            "min_relative_zncc": 0.7,
            "min_relative_zncc_long_move": 0.85,
        },
        "sift_index": {"enabled": True, "constellation_target": 50, "min_inliers": 8},
    }
    assert transform.description() == "Expand all track views"


def test_parse_a_setting():
    transform = _expand(" geometry.min_relative_zncc=0.5,")
    assert transform.params == {"geometry": {"min_relative_zncc": 0.5}}
    assert transform.description() == (
        "Expand all track views (geometry.min_relative_zncc=0.5)"
    )
    # In the order of the op's settings, as the text form writes them.
    both = _expand("geometry.min_relative_zncc=0.5,geometry.enabled=yes")
    assert both.description() == (
        "Expand all track views (geometry.enabled=on, geometry.min_relative_zncc=0.5)"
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
    assert [t.params for t in transforms[:4]] == [
        {},
        {"geometry": {"min_relative_zncc": 0.5}},
        {"geometry": {"min_relative_zncc": 0.25}},
        {},
    ]
    assert len(transforms) == 5


@pytest.mark.parametrize(
    "param, says",
    [
        (
            "geometry.enabled=off,sift_index.enabled=off",
            "`geometry.enabled`: no source of views",
        ),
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
        _expand(param)
    message = str(raised.value)
    assert message.startswith("Invalid value for --expand-track-views: ")
    assert says in message
    assert "--op-help expand_all_track_views" in message


def test_cli_op_help_prints_the_ops_settings_and_exits():
    """``--op-help expand_all_track_views`` needs no paths, and the command's
    own help names the option, its op and a setting to copy."""
    shown = CliRunner().invoke(main, ["xform", "--op-help", "expand_all_track_views"])
    assert shown.exit_code == 0, shown.output
    assert shown.output == op_help("expand_all_track_views")
    assert "\ngeometry.min_relative_zncc=0.7  (" in shown.output

    refused = CliRunner().invoke(main, ["xform", "--op-help", "expand_track_views"])
    assert refused.exit_code == 2
    assert 'unknown op "expand_track_views"' in refused.output
    assert all(op_id in refused.output for op_id in OPS)

    text = CliRunner().invoke(main, ["xform", "--help"]).output
    assert "--expand-track-views [KEY=VALUE][,KEY=VALUE]..." in text
    assert "--op-help expand_all_track_views" in " ".join(text.split())
    # What a person copies is printed whole on one line.
    assert "'geometry.min_relative_zncc=0.5'" in text


# ── Runs on the ground truth ────────────────────────────────────────────────


def _observations(recon, point):
    """Each observation of ``point``: its image and its keypoint."""
    rows = np.flatnonzero(np.asarray(recon.track_point_indexes) == point)
    images = np.asarray(recon.track_image_indexes)[rows]
    keypoints = np.asarray(recon.keypoints_xy)[rows]
    return [(int(i), tuple(k.tolist())) for i, k in zip(images, keypoints)]


def test_the_transform_adds_observations_and_prints_the_ops_outcome():
    """Read in place from the checked-in ground truth, never written: the run
    does not ask for the index, which it would build."""
    recon, _ = with_shortened_tracks(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    )
    printed = io.StringIO()
    with redirect_stdout(printed):
        out = _expand("sift_index.enabled=off").apply(recon)
    text = printed.getvalue()
    found = re.search(
        r"  added (\d+) observations? to (\d+) of 6 points \((\d+) candidates?\), all from "
        r"the geometry; geometry "
        r"search: (\d+) moved up to (\d\.\d) texels, \d+ refused at the edge of the "
        r"search\n",
        text,
    )
    assert found, text
    added, expanded, candidates, moved = map(int, found.groups()[:4])
    assert moved <= added
    assert 0.5 <= float(found[5]) <= 6.0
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
        settings = "geometry.min_relative_zncc=1,sift_index.enabled=off"
        out = _expand(settings).apply(recon)
    assert "added 0 observations to 0 of 6 points" in printed.getvalue()
    assert out.observation_count == recon.observation_count


def test_cli_expand_track_views(seoul_bull_ground_truth_sfmr):
    """The command builds the ``.sift`` files and the SIFT index that the
    workspace is missing and says so, writes the longer tracks, prints the op's
    outcome, and records the step with its setting in the output's metadata. A
    second run finds both."""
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
    assert "Expand all track views (geometry.min_relative_zncc=0.6)" in result.output
    found = re.search(r"added (\d+) observations? to (\d+) of 6 points", result.output)
    assert found, result.output
    added = int(found.group(1))
    assert added >= 1
    # Each build is reported once, the features before the index. A slow run
    # prints counts between the two lines, so they are found one by one.
    features = "  build SIFT features...\n"
    index = "  build SIFT index...\n"
    assert result.output.count(features) == 1, result.output
    assert result.output.count(index) == 1, result.output
    assert result.output.index(features) < result.output.index(index)
    assert "the SIFT index was not asked" not in result.output
    assert sift_index_path(recon).is_file()
    again = CliRunner().invoke(
        main,
        [
            "xform",
            str(input_sfmr),
            str(output_sfmr.with_name("again.sfmr")),
            "--expand-track-views",
            "geometry.min_relative_zncc=0.6",
        ],
    )
    assert again.exit_code == 0, again.output
    assert "build SIFT" not in again.output
    assert found[0] in again.output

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
        "Expand all track views (geometry.min_relative_zncc=0.6)"
    ]


def test_cli_looks_for_the_index_in_the_workspace(seoul_bull_workspace):
    """The step looks for the index of the input's images in the workspace, and
    builds it there from the ``.sift`` files, which it leaves alone; the file a
    release before wrote beside the input, here one that is no index, is not
    opened. A file at the index's own path that is no index fails the step, and is
    not opened with the index's source switched off."""
    embedded = SfmrReconstruction.load(seoul_bull_workspace).to_embedded_patches(
        normal="mean_viewing", extent_value=5.0
    )
    recon, _ = with_shortened_tracks(embedded, min_observations=4)
    input_sfmr = seoul_bull_workspace.with_name("shortened.sfmr")
    recon.save(str(input_sfmr), operation="test subset")
    input_sfmr.with_name("shortened-sift-index.kdf").write_bytes(b"not an index")
    output_sfmr = input_sfmr.with_name("expanded.sfmr")

    def run(*value):
        args = ["xform", str(input_sfmr), str(output_sfmr), "--expand-track-views"]
        return CliRunner().invoke(main, [*args, *value])

    result = run()
    assert result.exit_code == 0, result.output
    assert "  build SIFT index...\n" in result.output
    assert "build SIFT features" not in result.output

    output_sfmr.unlink()
    index = sift_index_path(recon)
    assert list(index.parent.glob("*.kdf")) == [index]
    index.write_bytes(b"not an index")
    failed = run()
    assert failed.exit_code == 1, failed.output
    assert not output_sfmr.exists()
    without = run("sift_index.enabled=off")
    assert without.exit_code == 0, without.output
    assert re.search(r"\(\d+ candidates?\), all from the geometry[;\n]", without.output)


def test_cli_says_why_it_extracts_no_features(seoul_bull_ground_truth_sfmr):
    """An input whose features another tool extracts gets none from this step,
    which prints the command that extracts them and goes on without the index."""
    workspace = seoul_bull_ground_truth_sfmr.parent
    recon, _ = with_shortened_tracks(
        SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    )
    input_sfmr = workspace / "shortened.sfmr"
    recon.save(str(input_sfmr), operation="test subset")
    with zipfile.ZipFile(input_sfmr) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    metadata["workspace"]["contents"]["feature_tool"] = "colmap"
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    with zipfile.ZipFile(input_sfmr, "w", zipfile.ZIP_STORED) as out:
        for name, raw in entries.items():
            out.writestr(name, raw)
    before = set(workspace.iterdir())
    output_sfmr = workspace / "expanded.sfmr"
    result = CliRunner().invoke(
        main, ["xform", str(input_sfmr), str(output_sfmr), "--expand-track-views"]
    )
    assert result.exit_code == 0, result.output
    text = result.output
    assert "  Warning: No SIFT features are extracted for " in text
    assert "sfm sift --extract" in text
    assert "the SIFT index was not asked: no image has a .sift file" in text
    assert set(workspace.iterdir()) == before | {output_sfmr}


def test_cli_a_bad_setting_is_rejected_before_loading(seoul_bull_ground_truth_sfmr):
    output_sfmr = seoul_bull_ground_truth_sfmr.with_name("rejected.sfmr")
    for value, says in [
        (
            "geometry.enabled=off,sift_index.enabled=off",
            "`geometry.enabled`: no source of views",
        ),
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
    captured: list[OpTransform] = []

    def _stub_apply(self, recon, cache=None):
        captured.append(self)
        return recon

    with patch.object(OpTransform, "apply", _stub_apply):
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
    assert [t.params for t in captured] == [{}]
    assert "[1/2] Expand all track views" in result.output
    assert "[2/2]" in result.output


def test_expand_track_views_rejects_sift_files(seoul_bull_workspace):
    """A sift_files input is refused before any image is read, with a pointer
    to the conversion."""
    output_sfmr = seoul_bull_workspace.with_name("rejected.sfmr")
    result = CliRunner().invoke(
        main,
        ["xform", str(seoul_bull_workspace), str(output_sfmr), "--expand-track-views"],
    )
    assert result.exit_code == 2, result.output
    assert "--to-embedded-patches" in result.output
    assert not output_sfmr.exists()
