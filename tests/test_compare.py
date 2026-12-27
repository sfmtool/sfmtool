# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for sfm compare command and compare_reconstructions."""

import io
import sys
from pathlib import Path

import click
import numpy as np
import pytest
from click.testing import CliRunner
from deadline.job_attachments.models import PathFormat

from sfmtool.reconstruction import RangeExpr
from sfmtool._commands.compare import _parse_labels
from sfmtool.compare import compare_reconstructions
from sfmtool.compare._fragments import (
    decompose_fragments,
    print_fragment_decomposition,
)
from sfmtool.align.core import ImageMatch
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.geometry import Se3Transform
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_from_recon
from sfmtool.xform import IncludeRangeFilter, SimilarityTransform, apply_transforms

from .conftest import SEOUL_BULL_GROUND_TRUTH


def _rot_quat_from_euler_angles(angles_rad):
    """Create a RotQuaternion from Euler angles (roll, pitch, yaw) in radians."""
    roll, pitch, yaw = angles_rad
    tx = Se3Transform.from_axis_angle(np.array([1, 0, 0]), roll)
    ty = Se3Transform.from_axis_angle(np.array([0, 1, 0]), pitch)
    tz = Se3Transform.from_axis_angle(np.array([0, 0, 1]), yaw)
    composed = tz @ ty @ tx
    return composed.rotation


def _apply_transforms_to_file(input_path, output_path, transforms):
    """Helper that wraps apply_transforms with file I/O for tests."""
    recon = SfmrReconstruction.load(input_path)
    recon = apply_transforms(recon, transforms)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recon.save(output_path, operation="xform_test")
    return output_path


def _capture_compare(recon1, recon2, name1="recon1", name2="recon2"):
    """Run compare_reconstructions and capture stdout."""
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()
    try:
        compare_reconstructions(recon1, recon2, recon1_name=name1, recon2_name=name2)
        return captured.getvalue()
    finally:
        sys.stdout = old_stdout


class TestCompareIdentical:
    """Test comparing a reconstruction with itself."""

    def test_all_images_match(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        output = _capture_compare(recon, recon)
        assert "Matching images: 17" in output
        assert "Only in reference: 0" in output
        assert "Only in target: 0" in output

    def test_camera_parameters_match(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        output = _capture_compare(recon, recon)
        assert "All parameters match" in output

    def test_same_sift_files(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        output = _capture_compare(recon, recon)
        assert "Same SIFT file: 17" in output

    def test_identity_alignment(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        output = _capture_compare(recon, recon)
        assert "RMS error:" in output
        for line in output.split("\n"):
            if "RMS error:" in line:
                rms = float(line.split(":")[-1].strip())
                assert rms < 0.2

    def test_all_points_correspond(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        n_points = recon.point_count
        output = _capture_compare(recon, recon)
        assert f"Corresponding point pairs: {n_points}" in output
        # Identical recon: every pair is at zero distance, so all fall within the
        # tightest relative threshold (distances are reported as % of scene scale).
        assert f"< 0.1%: {n_points} (100.0%)" in output

    def test_conclusion_identical(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        output = _capture_compare(recon, recon)
        assert "IDENTICAL" in output


class TestCompareTransformed:
    """Test comparing original with a similarity-transformed version."""

    def test_cameras_still_match(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        rotation = _rot_quat_from_euler_angles(np.radians([45, 30, 15]))
        transform = Se3Transform(rotation=rotation, translation=[10, 5, -3], scale=2.5)
        transformed_path = _apply_transforms_to_file(
            original_path,
            workspace / "transformed.sfmr",
            [SimilarityTransform(transform)],
        )

        original = SfmrReconstruction.load(original_path)
        transformed = SfmrReconstruction.load(transformed_path)
        output = _capture_compare(original, transformed)

        assert "All parameters match" in output
        assert "Matching images: 17" in output
        assert "Same SIFT file: 17" in output

    def test_alignment_recovers_inverse_scale(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent
        scale = 2.5

        rotation = _rot_quat_from_euler_angles(np.radians([45, 30, 15]))
        transform = Se3Transform(
            rotation=rotation, translation=[10, 5, -3], scale=scale
        )
        transformed_path = _apply_transforms_to_file(
            original_path,
            workspace / "transformed_scale.sfmr",
            [SimilarityTransform(transform)],
        )

        original = SfmrReconstruction.load(original_path)
        transformed = SfmrReconstruction.load(transformed_path)
        output = _capture_compare(original, transformed)

        for line in output.split("\n"):
            if "    Scale:" in line:
                recovered_scale = float(line.split(":")[-1].strip())
                expected_scale = 1.0 / scale
                assert abs(recovered_scale - expected_scale) < 0.01

    def test_distance_metric_is_scale_independent(self, seoul_bull_workspace):
        # A reconstruction compared against a 100x-scaled copy of itself must
        # report the same scale-independent stats as comparing it to a 1x copy:
        # the similarity alignment removes the gauge, and residuals are reported
        # as a percentage of scene scale. Only the absolute "scene scale" line
        # should differ (by 100x).
        original_path = seoul_bull_workspace
        workspace = original_path.parent
        original = SfmrReconstruction.load(original_path)
        n_points = original.point_count

        identity_rot = _rot_quat_from_euler_angles(np.radians([0, 0, 0]))

        def _compare_to_scaled(scale):
            transform = Se3Transform(
                rotation=identity_rot, translation=[0, 0, 0], scale=scale
            )
            scaled_path = _apply_transforms_to_file(
                original_path,
                workspace / f"scaled_{scale}.sfmr",
                [SimilarityTransform(transform)],
            )
            scaled = SfmrReconstruction.load(scaled_path)
            return _capture_compare(original, scaled)

        out_1x = _compare_to_scaled(1.0)
        out_100x = _compare_to_scaled(100.0)

        # Identical-up-to-scale => every pair within the tightest relative bucket,
        # regardless of the 100x gauge change.
        assert f"< 0.1%: {n_points} (100.0%)" in out_1x
        assert f"< 0.1%: {n_points} (100.0%)" in out_100x
        assert "IDENTICAL" in out_1x
        assert "IDENTICAL" in out_100x

        # The reported absolute scene scale tracks the gauge (~100x apart).
        def _scene_scale(output):
            for line in output.split("\n"):
                if "Reference scene scale:" in line:
                    return float(line.split(":")[1].split("(")[0].strip())
            raise AssertionError("scene scale not reported")

        # Reference is the unscaled recon in both runs, so the scale line is the
        # same — the point is that the *percentage* stats above are identical.
        assert _scene_scale(out_1x) == _scene_scale(out_100x)

    def test_features_identical_after_transform(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        transform = Se3Transform(translation=[1, 2, 3], scale=1.5)
        transformed_path = _apply_transforms_to_file(
            original_path,
            workspace / "transformed_feat.sfmr",
            [SimilarityTransform(transform)],
        )

        original = SfmrReconstruction.load(original_path)
        transformed = SfmrReconstruction.load(transformed_path)
        output = _capture_compare(original, transformed)

        assert "Only in reference (mean): 0.0" in output
        assert "Only in target (mean): 0.0" in output


class TestCompareFiltered:
    """Test comparing original with a filtered (subset) version."""

    def test_subset_matching(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        filtered_path = _apply_transforms_to_file(
            original_path,
            workspace / "filtered.sfmr",
            [IncludeRangeFilter(RangeExpr("5-12"))],
        )

        original = SfmrReconstruction.load(original_path)
        filtered = SfmrReconstruction.load(filtered_path)
        output = _capture_compare(original, filtered)

        assert "All parameters match" in output

        for line in output.split("\n"):
            if "Matching images:" in line:
                n = int(line.split(":")[-1].strip())
                assert n == 8
            if "Only in reference:" in line:
                n = int(line.split(":")[-1].strip())
                assert n == 9

        assert "Only in target: 0" in output

    def test_same_sift_for_matching(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        filtered_path = _apply_transforms_to_file(
            original_path,
            workspace / "filtered_sift.sfmr",
            [IncludeRangeFilter(RangeExpr("5-12"))],
        )

        original = SfmrReconstruction.load(original_path)
        filtered = SfmrReconstruction.load(filtered_path)
        output = _capture_compare(original, filtered)

        for line in output.split("\n"):
            if "Same SIFT file:" in line:
                n = int(line.split(":")[-1].strip())
                assert n == 8


class TestCompareTransformAndFilter:
    """Test combining transform and filter."""

    def test_transform_then_filter(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        rotation = _rot_quat_from_euler_angles(np.radians([20, 0, 0]))
        transform = Se3Transform(rotation=rotation, translation=[2, -1, 0.5], scale=1.5)
        modified_path = _apply_transforms_to_file(
            original_path,
            workspace / "xform_and_filter.sfmr",
            [
                SimilarityTransform(transform),
                IncludeRangeFilter(RangeExpr("1-10")),
            ],
        )

        original = SfmrReconstruction.load(original_path)
        modified = SfmrReconstruction.load(modified_path)
        output = _capture_compare(original, modified)

        assert "All parameters match" in output
        assert "Matching images: 10" in output

        for line in output.split("\n"):
            if "Only in reference:" in line:
                n = int(line.split(":")[-1].strip())
                assert n == 7

        for line in output.split("\n"):
            if "    Same SIFT file:" in line:
                n = int(line.split(":")[-1].strip())
                assert n == 10


class TestCompareCLI:
    """Test the CLI command."""

    def test_compare_same_file(self, seoul_bull_workspace):
        sfmr = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", sfmr, sfmr])
        assert result.exit_code == 0, result.output
        assert "Comparing reconstructions:" in result.output
        assert "Matching images: 17" in result.output
        assert "All parameters match" in result.output
        assert "Alignment succeeded!" in result.output
        assert "Comparing feature usage" in result.output
        assert "Comparing 3D points" in result.output
        assert "Comparison complete!" in result.output
        assert "Completed in" in result.output

    def test_image_paths_use_forward_slashes(self, seoul_bull_workspace, monkeypatch):
        """Each reconstruction's `Image paths` patterns use "/" as the image
        names do, even on a host whose separator is a backslash. The host is
        made to look like Windows, so the test checks that on every platform."""
        monkeypatch.setattr(
            PathFormat, "get_host_path_format", classmethod(lambda cls: cls.WINDOWS)
        )
        sfmr = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", sfmr, sfmr])
        assert result.exit_code == 0, result.output

        lines = result.output.splitlines()
        pattern_lines = [
            lines[i + 1] for i, line in enumerate(lines) if line == "    Image paths:"
        ]
        assert (
            pattern_lines
            == [
                "      test_17_image/seoul_bull_sculpture_%02d.jpg "
                "(17 files, sequence 1-17)"
            ]
            * 2
        )

    def test_non_sfmr_first_arg(self, tmp_path):
        p = tmp_path / "input.txt"
        p.touch()
        sfmr = tmp_path / "other.sfmr"
        sfmr.touch()
        result = CliRunner().invoke(main, ["compare", str(p), str(sfmr)])
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_non_sfmr_second_arg(self, tmp_path):
        sfmr = tmp_path / "input.sfmr"
        sfmr.touch()
        p = tmp_path / "other.txt"
        p.touch()
        result = CliRunner().invoke(main, ["compare", str(sfmr), str(p)])
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_compare_with_transformed(self, seoul_bull_workspace):
        original_path = seoul_bull_workspace
        workspace = original_path.parent

        transform = Se3Transform(translation=[5, 0, 0], scale=2.0)
        transformed_path = _apply_transforms_to_file(
            original_path,
            workspace / "cli_transformed.sfmr",
            [SimilarityTransform(transform)],
        )

        result = CliRunner().invoke(
            main, ["compare", str(original_path), str(transformed_path)]
        )
        assert result.exit_code == 0, result.output
        assert "Matching images: 17" in result.output
        assert "Scale:" in result.output


def _make_fragment_matches(rng, count, transform, name_offset=0):
    """Synthetic shared-camera matches whose source poses map to the reference
    through ``transform`` exactly (zero internal error)."""
    matches = []
    for k in range(count):
        source_center = rng.uniform(-1.0, 1.0, size=3)
        source_quat = _rot_quat_from_euler_angles(rng.uniform(-1.0, 1.0, size=3))
        target_center = np.asarray(transform @ source_center)
        # Same orientation-residual convention as the extrinsics comparison:
        # a zero-error camera satisfies q_target == q_source * R^-1.
        target_quat = source_quat * transform.rotation.conjugate()
        idx = name_offset + k
        matches.append(
            ImageMatch(
                image_name=f"frame_{idx:04d}.jpg",
                source_index=idx,
                target_index=idx,
                source_quat=source_quat,
                source_camera_center=source_center,
                target_quat=target_quat,
                target_camera_center=target_center,
            )
        )
    return matches


def _make_outlier_matches(rng, count, transform, name_offset):
    """Frames whose target pose is far from ``transform`` of the source pose."""
    matches = _make_fragment_matches(rng, count, transform, name_offset=name_offset)
    for m in matches:
        m.target_camera_center = m.target_camera_center + rng.uniform(3.0, 6.0, size=3)
        m.target_quat = m.target_quat * _rot_quat_from_euler_angles([0.0, 0.0, 1.0])
    return matches


class TestFragmentDecomposition:
    """RANSAC similarity decomposition of shared cameras into rigid fragments."""

    def _transform_a(self):
        rotation = _rot_quat_from_euler_angles(np.radians([10, -20, 30]))
        return Se3Transform(rotation=rotation, translation=[1, 2, 3], scale=2.0)

    def _transform_b(self):
        rotation = _rot_quat_from_euler_angles(np.radians([-40, 15, 5]))
        return Se3Transform(rotation=rotation, translation=[-4, 0, 2], scale=0.7)

    def test_two_fragments_and_outliers(self):
        rng = np.random.default_rng(7)
        t_a, t_b = self._transform_a(), self._transform_b()
        matches = (
            _make_fragment_matches(rng, 12, t_a, name_offset=0)
            + _make_fragment_matches(rng, 6, t_b, name_offset=12)
            + _make_outlier_matches(rng, 2, t_a, name_offset=18)
        )

        decomp = decompose_fragments(matches, scene_scale=1.0)

        assert len(decomp.components) == 2
        assert not decomp.is_single_rigid
        # Largest consensus first; exact synthetic poses => exact membership.
        assert len(decomp.components[0].indices) == 12
        assert len(decomp.components[1].indices) == 6
        assert set(decomp.components[0].indices) == set(range(12))
        assert set(decomp.components[1].indices) == set(range(12, 18))
        assert set(decomp.outlier_indices) == {18, 19}

        # Recovered per-component similarities match the constructions.
        assert decomp.components[0].transform.scale == pytest.approx(2.0, abs=1e-6)
        assert decomp.components[1].transform.scale == pytest.approx(0.7, abs=1e-6)
        assert np.max(decomp.components[0].pos_errors_pct) < 1e-6
        # arccos near 1.0 amplifies float noise; anything < 1e-3 deg is "exact".
        assert np.max(decomp.components[0].rot_errors_deg) < 1e-3

        # Outlier errors are measured against component 1 and are large.
        assert np.min(decomp.outlier_pos_errors_pct) > 100.0

        # Echo metric: 12 of 20 shared cameras form the largest gauge; the rest
        # (fragment 2 + outliers) are the echo, offset from where it places them.
        assert decomp.largest_fraction == pytest.approx(12 / 20)
        assert decomp.echo_offset_pct > 0.0
        assert "DETECTED" in decomp.echo_summary_line()

    def test_single_rigid_set(self):
        rng = np.random.default_rng(3)
        matches = _make_fragment_matches(rng, 10, self._transform_a())
        decomp = decompose_fragments(matches, scene_scale=1.0)
        assert decomp.is_single_rigid
        assert len(decomp.components[0].indices) == 10
        assert len(decomp.outlier_indices) == 0
        # A single rigid gauge has no echo.
        assert decomp.largest_fraction == 1.0
        assert decomp.echo_offset_pct == 0.0
        assert "none" in decomp.echo_summary_line()

    def test_single_fragment_with_outliers(self):
        rng = np.random.default_rng(11)
        t_a = self._transform_a()
        matches = _make_fragment_matches(rng, 9, t_a) + _make_outlier_matches(
            rng, 3, t_a, name_offset=9
        )
        decomp = decompose_fragments(matches, scene_scale=1.0)
        assert len(decomp.components) == 1
        assert not decomp.is_single_rigid
        assert set(decomp.outlier_indices) == {9, 10, 11}

    def test_min_size_demotes_small_groups_to_outliers(self):
        rng = np.random.default_rng(5)
        matches = _make_fragment_matches(
            rng, 12, self._transform_a()
        ) + _make_fragment_matches(rng, 3, self._transform_b(), name_offset=12)
        decomp = decompose_fragments(matches, scene_scale=1.0, min_size=5)
        assert len(decomp.components) == 1
        assert set(decomp.outlier_indices) == {12, 13, 14}

    def test_deterministic(self):
        rng = np.random.default_rng(7)
        t_a, t_b = self._transform_a(), self._transform_b()
        matches = _make_fragment_matches(rng, 12, t_a) + _make_fragment_matches(
            rng, 6, t_b, name_offset=12
        )
        first = decompose_fragments(matches, scene_scale=1.0)
        second = decompose_fragments(matches, scene_scale=1.0)
        assert [list(c.indices) for c in first.components] == [
            list(c.indices) for c in second.components
        ]

    def test_print_reports_components_and_outliers(self, capsys):
        rng = np.random.default_rng(7)
        t_a, t_b = self._transform_a(), self._transform_b()
        matches = (
            _make_fragment_matches(rng, 12, t_a)
            + _make_fragment_matches(rng, 6, t_b, name_offset=12)
            + _make_outlier_matches(rng, 2, t_a, name_offset=18)
        )
        decomp = decompose_fragments(matches, scene_scale=1.0)
        print_fragment_decomposition(
            decomp,
            image_names=[m.image_name for m in matches],
            pos_threshold_pct=3.5,
            rot_threshold_deg=5.0,
            min_size=5,
        )
        out = capsys.readouterr().out
        assert "Fragment decomposition (RANSAC similarity, 20 shared cameras)" in out
        assert "Components: 2, outlier frames: 2" in out
        assert "Component 1: 12 cameras" in out
        assert "Component 2: 6 cameras" in out
        # Inter-component similarity: scale ratio of the two constructions.
        assert "Vs component 1: scale x0.3500" in out
        assert "Outlier frames (errors vs component 1):" in out
        assert "frame_0018.jpg" in out and "frame_0019.jpg" in out

    def test_cli_no_fragment_section_for_identical(self, seoul_bull_workspace):
        # Back-compat: a clean single-component comparison with no outliers
        # prints no fragment section unless --fragments is passed.
        p = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", p, p])
        assert result.exit_code == 0, result.output
        assert "Fragment decomposition" not in result.output

    def test_cli_fragments_flag_forces_section(self, seoul_bull_workspace):
        p = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", p, p, "--fragments"])
        assert result.exit_code == 0, result.output
        assert "Fragment decomposition" in result.output
        assert "Components: 1, outlier frames: 0" in result.output
        # A single rigid set does not change the conclusion.
        assert "decompose into" not in result.output


class TestCompareCoordinateAndStrips:
    """Cross-backend coordinate matching, the --strips montage, and helpers."""

    def test_get_sift_path_from_recon(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        name = recon.image_names[0]
        path = get_sift_path_from_recon(recon, name)
        assert path.name == Path(name).name + ".sift"
        assert path.exists()

    def test_parse_labels(self):
        assert _parse_labels("ref,tgt") == ("ref", "tgt")
        assert _parse_labels(" OLD , NEW ") == ("OLD", "NEW")
        for bad in ("only", "a,b,c", "a,", ",b"):
            with pytest.raises(click.UsageError):
                _parse_labels(bad)

    def test_cli_compare_auto_uses_feature_index(self, seoul_bull_workspace):
        # Identical inputs share .sift hashes, so auto-resolution keys on
        # feature index rather than 2D keypoint coordinate.
        p = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", p, p])
        assert result.exit_code == 0, result.output
        assert "by feature index" in result.output

    def test_cli_compare_by_coordinate(self, seoul_bull_workspace):
        p = str(seoul_bull_workspace)
        result = CliRunner().invoke(main, ["compare", p, p, "--by-coordinate"])
        assert result.exit_code == 0, result.output
        assert "by keypoint coordinate" in result.output

    def test_by_feature_index_refuses_embedded_patches(self):
        # An embedded_patches reconstruction has no feature indexes.
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        with pytest.raises(ValueError, match=r"--by-coordinate"):
            compare_reconstructions(truth, truth, by_coordinate=False)

    def test_cli_strips_writes_montage(self, seoul_bull_workspace, tmp_path):
        # Full vs a filtered subset: the full reconstruction keeps points unique
        # to it, exercising the overview "unique to <label>" rows under custom
        # labels.
        original_path = seoul_bull_workspace
        workspace = original_path.parent
        filtered_path = _apply_transforms_to_file(
            original_path,
            workspace / "strips_filtered.sfmr",
            [IncludeRangeFilter(RangeExpr("5-12"))],
        )
        out = tmp_path / "new" / "strips.png"  # the directory is made
        result = CliRunner().invoke(
            main,
            [
                "compare",
                str(original_path),
                str(filtered_path),
                "--strips",
                str(out),
                "--strips-num",
                "8",
                "--strips-labels",
                "OLD,NEW",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "--strips: wrote" in result.output
        assert "normal refinement mean agreement ref=0." in result.output
        assert "ΔΦ" not in result.output
        assert out.exists() and out.stat().st_size > 0

    def test_strips_refine_turns_listed_points(self, seoul_bull_workspace):
        # A sift_files recon is converted and its listed points get the grown
        # plane's normals; the strips read them, and the others keep theirs.
        from sfmtool.strips._solve import _SolveStrips

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        engine = _SolveStrips(recon, recon.workspace_dir, patch=32, extent_factor=2.5)
        before = {p: np.asarray(engine._frame(p).normal) for p in range(6)}
        agreement = engine.refine([0, 1, 2])
        assert 0.0 < agreement <= 1.0
        assert sorted(engine._refined_frames) == [0, 1, 2]
        for p in (0, 1, 2):
            normal = np.asarray(engine._frame(p).normal)
            assert not np.allclose(normal, before[p])
            assert np.isclose(np.linalg.norm(normal), 1.0)
        for p in (3, 4, 5):
            np.testing.assert_array_equal(engine._frame(p).normal, before[p])

    def test_strips_ncc_rank_leaves_out_a_strip_with_no_ncc(
        self, seoul_bull_workspace, tmp_path, monkeypatch
    ):
        # A strip whose views share no sample with image data has no NCC: the
        # ncc ranking leaves it out and orders the rest by their scores.
        from sfmtool.strips import _compare
        from sfmtool.strips._solve import _SolveStrips

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        render = _SolveStrips.strip
        # Each ranked point's stand-in score, in the order the ranking asks:
        # the first point asked has none, the others 1, 2, 3, ...
        scores = {}
        rendered = []

        def scored(self, pid, *, tile, **kwargs):
            if tile != _compare._PATCH:
                rendered.append(int(pid))
                return render(self, pid, tile=tile, **kwargs)
            if int(pid) not in scores:
                scores[int(pid)] = float("nan") if not scores else float(len(scores))
            return np.zeros((tile, tile, 3), np.uint8), scores[int(pid)], 3

        monkeypatch.setattr(_SolveStrips, "strip", scored)
        n = len(recon.image_names)
        _compare.render_comparison_strips(
            recon,
            recon,
            [(i, i) for i in range(n)],
            Se3Transform(),
            tmp_path / "ncc.png",
            num=3,
            refine=False,
            rank="ncc",
            end="low",
        )
        assert len(scores) > 4
        nan_point = next(p for p, s in scores.items() if np.isnan(s))
        lowest = sorted((p for p in scores if p != nan_point), key=scores.get)[:3]
        # Each row renders the reference's strip, then the target's.
        assert rendered[::2] == lowest
        assert nan_point not in rendered

    def test_cli_strips_refused_run_keeps_stored_normals(
        self, seoul_bull_workspace, tmp_path, monkeypatch
    ):
        from sfmtool import ops

        def refuse(op_id, recon, params, **kwargs):
            raise ValueError("the reconstruction stores no keypoints")

        monkeypatch.setattr(ops, "run", refuse)
        p = str(seoul_bull_workspace)
        out = tmp_path / "strips.png"
        result = CliRunner().invoke(
            main, ["compare", p, p, "--strips", str(out), "--strips-num", "4"]
        )
        assert result.exit_code == 0, result.output
        assert (
            "--strips: kept the reference normals as stored "
            "(the reconstruction stores no keypoints)" in result.output
        )
        assert "normal refinement mean agreement ref=n/a target=n/a" in result.output
        assert out.exists()

    def test_cli_strips_single_axis(self, seoul_bull_workspace, tmp_path):
        # A geometry-only single axis with an explicit end (no normal refine).
        original_path = seoul_bull_workspace
        workspace = original_path.parent
        transformed_path = _apply_transforms_to_file(
            original_path,
            workspace / "strips_axis.sfmr",
            [SimilarityTransform(Se3Transform(translation=[1, 0, 0], scale=1.0))],
        )
        out = tmp_path / "axis.png"
        result = CliRunner().invoke(
            main,
            [
                "compare",
                str(original_path),
                str(transformed_path),
                "--strips",
                str(out),
                "--strips-num",
                "6",
                "--strips-rank",
                "view-angle",
                "--strips-end",
                "high",
                "--strips-no-refine",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out.exists() and out.stat().st_size > 0
