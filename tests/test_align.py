# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the sfm align CLI command and multi-alignment logic."""

import re
import shutil

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.reconstruction import RangeExpr
from sfmtool.align import by_points
from sfmtool.align.multi import (
    _build_connectivity_graph,
    align_reconstructions,
)
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.geometry import RotQuaternion, Se3Transform
from sfmtool.cli import main
from sfmtool.xform import (
    AlignToTransform,
    IncludeRangeFilter,
    SimilarityTransform,
    apply_transforms,
)

from .conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

BULL_V02 = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"


def _apply_transforms_to_file(input_path, output_path, transforms):
    """Helper that wraps apply_transforms with file I/O."""
    recon = SfmrReconstruction.load(input_path)
    recon = apply_transforms(recon, transforms)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recon.save(output_path, operation="xform_test")
    return output_path


# ---------------------------------------------------------------------------
# estimate_alignment binding (Rust least-squares fit + trimming, via PyO3)
# ---------------------------------------------------------------------------


class TestEstimateAlignment:
    """Exercise the estimate_alignment binding and its keyword arguments: the
    single-shot similarity, the trimmed refit and the rigid fit."""

    @staticmethod
    def _make_similarity(n, scale, translation, seed):
        # 90-degree rotation about Z, applied as target = scale * R @ src + t.
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rng = np.random.default_rng(seed)
        source = rng.uniform(-5.0, 5.0, size=(n, 3))
        target = scale * (source @ rot.T) + np.asarray(translation)
        return source, target, rot

    def test_default_is_single_shot_similarity(self):
        from sfmtool.analysis import estimate_alignment

        source, target, _ = self._make_similarity(12, 1.7, [2.0, -3.0, 1.0], seed=1)
        t = estimate_alignment(source, target)
        assert np.isclose(t.scale, 1.7, atol=1e-9)
        np.testing.assert_allclose(t.apply_to_points(source), target, atol=1e-8)

    def test_trimming_rejects_outliers(self):
        from sfmtool.analysis import estimate_alignment

        source, target, _ = self._make_similarity(30, 1.7, [2.0, -3.0, 1.0], seed=2)
        clean = target.copy()
        # Corrupt ~20% of correspondences with large target offsets.
        target[::5] += np.array([40.0, -35.0, 30.0])

        # A plain fit is dragged off by the outliers; trimming recovers.
        plain = estimate_alignment(source, target)
        trimmed = estimate_alignment(source, target, rounds=5, keep_fraction=0.7)
        assert not np.isclose(plain.scale, 1.7, atol=1e-3)
        assert np.isclose(trimmed.scale, 1.7, atol=1e-6)
        # Inlier rows map back onto their clean targets under the trimmed fit.
        recovered = trimmed.apply_to_points(source)
        inliers = np.ones(len(source), dtype=bool)
        inliers[::5] = False
        np.testing.assert_allclose(recovered[inliers], clean[inliers], atol=1e-5)

    def test_rigid_fit_keeps_scale_one(self):
        from sfmtool.analysis import estimate_alignment

        source = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        target = source * 3.0  # a scaled target...
        rigid = estimate_alignment(source, target, estimate_scale=False)
        assert np.isclose(rigid.scale, 1.0, atol=1e-12)  # ...but rigid pins scale=1


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------


class TestHelperFunctions:
    def test_build_connectivity_graph(self, seoul_bull_sfmr_only):
        # Copied without its .sift files, so no image's file hash is known and
        # every image pairs by name.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        graph = _build_connectivity_graph([recon, recon])
        assert 1 in graph[0]
        assert 0 in graph[1]
        assert len(graph[0][1]["pairs"]) == 17
        assert graph[0][1]["by_name"] == 17


# ---------------------------------------------------------------------------
# Alignment core tests
# ---------------------------------------------------------------------------


class TestAlignReconstructionsPoints:
    """Test align_reconstructions with point-based method."""

    def test_align_transformed_recovery(self, seoul_bull_sfmr_only):
        """Alignment should recover the inverse of an applied transform."""
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        transform = Se3Transform(translation=[5, 0, 0], scale=2.0)
        transformed = apply_transforms(recon, [SimilarityTransform(transform)])

        result = align_reconstructions(
            reference=recon,
            to_align=[transformed],
            method="points",
        )

        assert result.aligned[0] is not None
        assert result.total_shared_images == 17

    def test_align_identical(self, seoul_bull_sfmr_only):
        """Aligning identical reconstructions should succeed with near-zero error."""
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        result = align_reconstructions(
            reference=recon,
            to_align=[recon],
            method="points",
        )
        assert result.aligned[0] is not None

    def test_align_no_shared_images(self, seoul_bull_sfmr_only):
        """Aligning reconstructions with no shared images should fail gracefully."""
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # Filter to disjoint image sets
        subset1 = apply_transforms(recon, [IncludeRangeFilter(RangeExpr("1-5"))])
        subset2 = apply_transforms(recon, [IncludeRangeFilter(RangeExpr("10-17"))])

        result = align_reconstructions(
            reference=subset1,
            to_align=[subset2],
            method="points",
        )
        assert result.aligned[0] is None
        assert result.failures == [
            "it shares no images with the reference or another input"
        ]


class TestAlignPointsAtInfinity:
    """Points at infinity (directions, not metric locations) give no point
    correspondence, to the finder `sfm compare` and `sfm merge` use or to
    alignment."""

    def test_correspondences_exclude_points_at_infinity(self, seoul_bull_sfmr_only):
        """find_point_correspondences drops pairs where either point is w=0."""
        from sfmtool._point_correspondence import find_point_correspondences

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        shared = [(i, i) for i in range(recon.image_count)]

        corr_all, _, _ = find_point_correspondences(recon, recon, shared)

        # Mark the first five points as at infinity.
        xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
        xyzw[:5, 3] = 0.0
        inf_recon = recon.clone_with_changes(positions=xyzw)
        inf_ids = set(
            np.flatnonzero(np.asarray(inf_recon.point_is_at_infinity)).tolist()
        )
        assert len(inf_ids) >= 5

        corr_inf, src_pos, tgt_pos = find_point_correspondences(
            inf_recon, inf_recon, shared
        )

        # No infinity point survives as a correspondence (either side).
        assert inf_ids.isdisjoint(corr_inf.keys())
        assert inf_ids.isdisjoint(corr_inf.values())
        # Returned positions are all finite.
        assert np.all(np.isfinite(src_pos))
        assert np.all(np.isfinite(tgt_pos))
        # Exactly the infinity points were removed vs. the all-finite run.
        assert len(corr_inf) == len(corr_all) - len(inf_ids & set(corr_all.keys()))

    def test_align_succeeds_with_shared_infinity_points(self, seoul_bull_sfmr_only):
        """Point alignment runs cleanly when shared w=0 points are present."""
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
        xyzw[:20, 3] = 0.0
        inf_recon = recon.clone_with_changes(positions=xyzw)

        transform = Se3Transform(translation=[5, 0, 0], scale=2.0)
        transformed = apply_transforms(inf_recon, [SimilarityTransform(transform)])

        result = align_reconstructions(
            reference=inf_recon, to_align=[transformed], method="points"
        )
        assert result.aligned[0] is not None
        assert result.total_shared_images == 17


def _moved(recon):
    """``recon`` put through a known similarity."""
    rotation = RotQuaternion.from_axis_angle([1.0, 2.0, 3.0], np.radians(40.0))
    transform = Se3Transform(rotation=rotation, translation=[3, -2, 1], scale=1.7)
    return apply_transforms(recon, [SimilarityTransform(transform)])


def _disturbed(recon, degrees, seed):
    """``recon`` with every camera turned by ``degrees`` about a random axis and
    moved by 2 % of the cameras' spread, its points and keypoints kept."""
    rng = np.random.default_rng(seed)
    centres = _camera_centers(recon)
    spread = float(
        np.median(np.linalg.norm(centres - np.median(centres, axis=0), axis=1))
    )
    quaternions, translations = [], []
    for q, centre in zip(recon.quaternions_wxyz, centres):
        turn = RotQuaternion.from_axis_angle(rng.normal(size=3), np.radians(degrees))
        rotation = (
            turn.to_rotation_matrix()
            @ RotQuaternion.from_wxyz_array(q).to_rotation_matrix()
        )
        moved = centre + rng.normal(size=3) * 0.02 * spread / np.sqrt(3.0)
        quaternions.append(
            np.asarray(RotQuaternion.from_rotation_matrix(rotation).to_wxyz_array())
        )
        translations.append(-rotation @ moved)
    return recon.clone_with_changes(
        quaternions_wxyz=np.array(quaternions), translations=np.array(translations)
    )


def _camera_centers(recon):
    return np.array(
        [
            RotQuaternion.from_wxyz_array(q).camera_center(t)
            for q, t in zip(recon.quaternions_wxyz, recon.translations)
        ]
    )


class TestAlignPointsEmbeddedPatches:
    """Point alignment of ``embedded_patches`` reconstructions, which have no
    feature indexes: their tracks are cross-triangulated from their inline
    keypoints."""

    def test_embedded_pair_recovers_known_transform(self):
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        assert truth.track_feature_indexes is None

        result = align_reconstructions(
            reference=truth, to_align=[_moved(truth)], method="points"
        )

        aligned = result.aligned[0]
        assert aligned is not None
        finite = ~np.asarray(truth.point_is_at_infinity)
        np.testing.assert_allclose(
            aligned.positions[finite], truth.positions[finite], atol=1e-6
        )
        np.testing.assert_allclose(
            _camera_centers(aligned), _camera_centers(truth), atol=1e-6
        )

    def test_embedded_onto_sift_files_recovers_known_transform(
        self, seoul_bull_workspace_once
    ):
        # The embedded_patches copy carries the reference's keypoints inline,
        # so each side's tracks triangulate through the other's cameras.
        reference = SfmrReconstruction.load(seoul_bull_workspace_once)
        embedded = reference.to_embedded_patches()

        result = align_reconstructions(
            reference=reference, to_align=[_moved(embedded)], method="points"
        )

        aligned = result.aligned[0]
        assert aligned is not None
        finite = ~np.asarray(reference.point_is_at_infinity)
        np.testing.assert_allclose(
            aligned.positions[finite], reference.positions[finite], atol=1e-6
        )

    def test_align_to_embedded_reference(self):
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)

        aligned = AlignToTransform(SEOUL_BULL_GROUND_TRUTH).apply(_moved(truth))

        finite = ~np.asarray(truth.point_is_at_infinity)
        np.testing.assert_allclose(
            aligned.positions[finite], truth.positions[finite], atol=1e-6
        )


class TestAlignReconstructionsCameras:
    """Test align_reconstructions with camera-based method."""

    def test_align_transformed_recovery(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        transform = Se3Transform(translation=[5, 0, 0], scale=2.0)
        transformed = apply_transforms(recon, [SimilarityTransform(transform)])

        result = align_reconstructions(
            reference=recon,
            to_align=[transformed],
            method="cameras",
        )
        assert result.aligned[0] is not None
        assert result.total_shared_images == 17


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestAlignCLI:
    def test_align_points_default(self, seoul_bull_sfmr_only, tmp_path):
        """Default align (points) succeeds and produces output."""
        ref = seoul_bull_sfmr_only
        workspace = ref.parent

        transform = Se3Transform(translation=[3, 0, 0], scale=1.5)
        target_path = _apply_transforms_to_file(
            ref,
            workspace / "target_for_align.sfmr",
            [SimilarityTransform(transform)],
        )
        output_dir = tmp_path / "aligned"

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(ref),
                str(target_path),
                "-o",
                str(output_dir),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Successfully aligned: 1/1" in result.output
        assert "Results saved to:" in result.output
        assert (output_dir / ref.name).exists()
        assert (output_dir / target_path.name).exists()

    def test_align_cameras_method(self, seoul_bull_sfmr_only, tmp_path):
        ref = seoul_bull_sfmr_only
        workspace = ref.parent

        transform = Se3Transform(translation=[2, 1, 0], scale=1.2)
        target_path = _apply_transforms_to_file(
            ref,
            workspace / "target_cam.sfmr",
            [SimilarityTransform(transform)],
        )
        output_dir = tmp_path / "aligned_cam"

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(ref),
                str(target_path),
                "-o",
                str(output_dir),
                "--method",
                "cameras",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Using camera-based alignment" in result.output
        assert "Successfully aligned: 1/1" in result.output

    def test_align_non_sfmr_reference(self, tmp_path):
        p = tmp_path / "ref.txt"
        p.touch()
        target = tmp_path / "target.sfmr"
        target.touch()
        result = CliRunner().invoke(
            main, ["align", str(p), str(target), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_align_non_sfmr_target(self, tmp_path):
        ref = tmp_path / "ref.sfmr"
        ref.touch()
        target = tmp_path / "target.txt"
        target.touch()
        result = CliRunner().invoke(
            main, ["align", str(ref), str(target), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_align_basename_collision_rejected(self, tmp_path):
        """Inputs sharing a basename are rejected rather than silently overwritten."""
        ref = tmp_path / "a" / "recon.sfmr"
        other = tmp_path / "b" / "recon.sfmr"
        ref.parent.mkdir()
        other.parent.mkdir()
        ref.touch()
        other.touch()
        result = CliRunner().invoke(
            main, ["align", str(ref), str(other), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert "recon.sfmr" in result.output
        assert "overwrite each other" in result.output
        # Nothing should have been written to the output directory.
        assert not (tmp_path / "out").exists()

    def test_align_same_file_twice_rejected(self, tmp_path):
        """Passing the same file as reference and target is rejected as a collision."""
        ref = tmp_path / "recon.sfmr"
        ref.touch()
        result = CliRunner().invoke(
            main, ["align", str(ref), str(ref), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert "overwrite each other" in result.output

    def test_names_that_differ_only_in_letter_case_rejected(self, tmp_path):
        ref = tmp_path / "a" / "K.sfmr"
        other = tmp_path / "b" / "k.sfmr"
        for path in (ref, other):
            path.parent.mkdir()
            path.touch()
        result = CliRunner().invoke(
            main, ["align", str(ref), str(other), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code == 1
        assert f"'{ref}' and '{other}'" in result.output
        assert "differ only in letter case" in result.output
        assert not (tmp_path / "out").exists()

    def test_links_of_one_name_to_two_files_rejected(self, tmp_path):
        # An output takes the name the input was given by, not its target's.
        links = []
        for name in ("a", "b"):
            (tmp_path / f"{name}.sfmr").touch()
            link = tmp_path / name / "x.sfmr"
            link.parent.mkdir()
            try:
                link.symlink_to(tmp_path / f"{name}.sfmr")
            except OSError as e:
                pytest.skip(f"cannot create a symlink: {e}")
            links.append(str(link))
        result = CliRunner().invoke(
            main, ["align", *links, "-o", str(tmp_path / "out")]
        )
        assert result.exit_code == 1
        assert "overwrite each other" in result.output

    def test_an_existing_output_is_kept(self, seoul_bull_sfmr_only, tmp_path):
        # Only the second input's name is taken, and by a file unlike it: the
        # command stops before it writes the first output.
        ref = seoul_bull_sfmr_only
        other = _apply_transforms_to_file(
            ref,
            ref.parent / "other.sfmr",
            [SimilarityTransform(Se3Transform(translation=[3, 0, 0]))],
        )
        output_dir = tmp_path / "aligned"
        output_dir.mkdir()
        (output_dir / "other.sfmr").write_bytes(b"kept")
        (output_dir / "notes.txt").write_bytes(b"not in the way")

        command = ["align", str(ref), str(other), "-o", str(output_dir)]
        result = CliRunner().invoke(main, command)

        assert result.exit_code == 1, result.output
        assert f"{output_dir} already holds other.sfmr. Nothing was" in result.output
        assert "Loading" not in result.output
        assert {p.name: p.read_bytes() for p in output_dir.iterdir()} == {
            "other.sfmr": b"kept",
            "notes.txt": b"not in the way",
        }

        # With the file gone, the directory's other file does not matter.
        (output_dir / "other.sfmr").unlink()
        result = CliRunner().invoke(main, command)
        assert result.exit_code == 0, result.output
        assert (output_dir / "notes.txt").read_bytes() == b"not in the way"

    def test_an_input_in_the_output_directory_is_kept(self, tmp_path):
        ref = tmp_path / "ref.sfmr"
        other = tmp_path / "elsewhere" / "other.sfmr"
        other.parent.mkdir()
        ref.write_bytes(b"the reference")
        other.touch()
        result = CliRunner().invoke(
            main, ["align", str(ref), str(other), "-o", str(tmp_path)]
        )
        assert result.exit_code == 1
        assert "already holds ref.sfmr (an input). Nothing" in result.output
        assert "delete" not in result.output
        assert ref.read_bytes() == b"the reference"
        assert not (tmp_path / "other.sfmr").exists()

    def test_input_sharing_no_images_fails_the_command(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        # Disjoint image sets: the input is never aligned, the command says why
        # and exits 1, and only the reference is written.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        workspace = seoul_bull_sfmr_only.parent
        first = workspace / "first.sfmr"
        last = workspace / "last.sfmr"
        apply_transforms(recon, [IncludeRangeFilter(RangeExpr("1-5"))]).save(
            first, operation="align_test"
        )
        apply_transforms(recon, [IncludeRangeFilter(RangeExpr("10-17"))]).save(
            last, operation="align_test"
        )
        output_dir = tmp_path / "aligned"

        result = CliRunner().invoke(
            main, ["align", str(first), str(last), "-o", str(output_dir)]
        )

        assert result.exit_code == 1, result.output
        assert (
            "Could not align last.sfmr: it shares no images with the reference "
            "or another input"
        ) in result.output
        assert "1 of 1 reconstruction could not be aligned." in result.output
        assert sorted(p.name for p in output_dir.iterdir()) == ["first.sfmr"]

    def test_unreadable_keypoints_fail_one_input_and_keep_the_others(
        self, seoul_bull_sfmr_only, seoul_bull_v16_without_keypoints, tmp_path
    ):
        # A moved copy of the reference aligns. The version 16 copy carries no
        # inline keypoints and has no .sift files to read them from, so no
        # track of it can be cross-triangulated: it fails with the reason, and
        # the others are still written.
        reference = SfmrReconstruction.load(seoul_bull_sfmr_only)
        moved = seoul_bull_sfmr_only.parent / "moved.sfmr"
        _moved(reference).save(moved, operation="align_test")
        output_dir = tmp_path / "aligned"

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(seoul_bull_sfmr_only),
                str(moved),
                str(seoul_bull_v16_without_keypoints),
                "-o",
                str(output_dir),
            ],
        )

        assert result.exit_code == 1, result.output
        assert "Successfully aligned: 1/2" in result.output
        assert (
            f"Could not align {seoul_bull_v16_without_keypoints.name}: the source "
            "reconstruction has no inline keypoints, and its .sift files could not "
            "supply them"
        ) in result.output
        assert "1 of 2 reconstructions could not be aligned." in result.output
        assert sorted(p.name for p in output_dir.iterdir()) == sorted(
            [seoul_bull_sfmr_only.name, "moved.sfmr"]
        )

    def test_a_point_fit_prints_its_warnings_and_still_aligns(self, tmp_path):
        # The checked-in ground truth, and a copy with every camera turned 2°
        # about a random axis and moved by 2 % of the camera spread, its points
        # and keypoints kept, as an unconverged solve's are. The tracks
        # triangulated through the turned cameras do not meet where the
        # stored points are, so well under the 85 % bar of the correspondences
        # fit (61 % when this was written); the fit still aligns. Both files
        # are fixed data, so the share differs between platforms only by
        # rounding.
        shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
        reference = tmp_path / BULL_V02.name
        shutil.copy(BULL_V02, reference)
        disturbed = tmp_path / "disturbed.sfmr"
        _disturbed(SfmrReconstruction.load(reference), degrees=2.0, seed=11).save(
            disturbed, operation="align_test"
        )

        result = CliRunner().invoke(
            main,
            ["align", str(reference), str(disturbed), "-o", str(tmp_path / "out")],
        )

        assert result.exit_code == 0, result.output
        assert "Successfully aligned: 1/1" in result.output
        found = re.search(
            r"WARNING: only (\d+)% of the point correspondences fit the transform "
            r"\(warning below 85%\): part of one reconstruction may be placed "
            r"wrongly or its poses may not have converged",
            result.output,
        )
        assert found, result.output
        assert int(found.group(1)) < 75, found.group(0)
        assert re.search(
            r"Weighted RMS: \d+\.\d+, normalised RMS: \d+\.\d+", result.output
        ), result.output

    @pytest.mark.parametrize(
        ("method", "target"),
        [
            ("points", "sfmtool.align.by_points.estimate_alignment_from_points"),
            ("cameras", "sfmtool.align.multi.estimate_pairwise_alignment"),
        ],
    )
    def test_fault_in_the_code_is_not_caught(
        self, seoul_bull_sfmr_only, tmp_path, monkeypatch, method, target
    ):
        # Only the failures the inputs can cause are reported as a failed
        # alignment; any other exception keeps its type and traceback.
        def broken(*args, **kwargs):
            raise TypeError("a fault in the code")

        monkeypatch.setattr(target, broken)
        reference = SfmrReconstruction.load(seoul_bull_sfmr_only)
        moved = seoul_bull_sfmr_only.parent / "moved.sfmr"
        _moved(reference).save(moved, operation="align_test")

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(seoul_bull_sfmr_only),
                str(moved),
                "-o",
                str(tmp_path / "aligned"),
                "--method",
                method,
            ],
        )

        assert isinstance(result.exception, TypeError), result.output
        assert str(result.exception) == "a fault in the code"

    def test_memory_running_out_is_a_command_error(self, tmp_path, monkeypatch):
        # What a save raises when the compressor cannot allocate.
        message = "I/O error: zstd compression failed: out of memory"

        def out_of_memory(**kwargs):
            raise MemoryError(message)

        monkeypatch.setattr("sfmtool._commands.align.align_command", out_of_memory)
        path = str(BULL_V02)
        result = CliRunner().invoke(
            main, ["align", path, path, "-o", str(tmp_path / "aligned")]
        )

        assert isinstance(result.exception, SystemExit), result.exception
        assert result.exit_code == 1
        assert f"Error: {message}" in result.output

    def test_aligned_positions_close_to_reference(self, seoul_bull_sfmr_only, tmp_path):
        """After alignment, camera positions should be close to the reference."""
        ref = seoul_bull_sfmr_only
        workspace = ref.parent

        transform = Se3Transform(translation=[5, 0, 0], scale=2.0)
        target_path = _apply_transforms_to_file(
            ref,
            workspace / "target_verify.sfmr",
            [SimilarityTransform(transform)],
        )
        output_dir = tmp_path / "aligned_verify"

        result = CliRunner().invoke(
            main,
            ["align", str(ref), str(target_path), "-o", str(output_dir)],
        )
        assert result.exit_code == 0, result.output

        # Load reference and aligned, compare positions
        ref_recon = SfmrReconstruction.load(output_dir / ref.name)
        aligned_recon = SfmrReconstruction.load(output_dir / target_path.name)

        # Positions should be very close after alignment
        ref_positions = ref_recon.positions
        aligned_positions = aligned_recon.positions
        assert ref_positions.shape == aligned_positions.shape

        distances = np.linalg.norm(aligned_positions - ref_positions, axis=1)
        assert np.mean(distances) < 0.01


# ---------------------------------------------------------------------------
# Image pairing by file hash
# ---------------------------------------------------------------------------


def _embedded_copy(reference_path, tmp_path, name, **changes):
    """An ``embedded_patches`` copy of the ``sift_files`` reconstruction at
    ``reference_path``, with ``changes`` applied and moved by a known
    similarity, saved as ``tmp_path / name``. It stores each image's file hash,
    which it reads from the reference's ``.sift`` files."""
    reference = SfmrReconstruction.load(reference_path)
    embedded = reference.to_embedded_patches()
    if changes:
        embedded = embedded.clone_with_changes(**changes)
    path = tmp_path / name
    _moved(embedded).save(path, operation="align_test")
    return reference, path


def _rotated(names):
    """Every name moved to the next image: the same names, each on another file."""
    return names[1:] + names[:1]


class TestAlignPairsImagesByFileHash:
    """`sfm align` pairs images by the hash of the image file, then by name."""

    @pytest.mark.parametrize("method", ["points", "cameras"])
    def test_names_moved_to_other_files_still_pair_by_file(
        self, seoul_bull_workspace_once, tmp_path, method
    ):
        # The sift_files reference's hashes come from its .sift files; the
        # embedded copy stores them. Every name of the copy is on another
        # image, so pairing by name would pair every image with the wrong one.
        reference = SfmrReconstruction.load(seoul_bull_workspace_once)
        _, target_path = _embedded_copy(
            seoul_bull_workspace_once,
            tmp_path,
            "shuffled.sfmr",
            image_names=_rotated(reference.image_names),
        )
        output_dir = tmp_path / "aligned"

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(seoul_bull_workspace_once),
                str(target_path),
                "-o",
                str(output_dir),
                "--method",
                method,
            ],
        )

        assert result.exit_code == 0, result.output
        # Every image pairs by its file, which leaves no name pair to report.
        assert "images paired: 17 by file hash, 0 by name\n" in result.output
        assert "Paired by name, different files" not in result.output
        assert "Successfully aligned: 1/1" in result.output
        aligned = SfmrReconstruction.load(output_dir / target_path.name)
        # Image i of the copy is image i of the reference under another name.
        np.testing.assert_allclose(
            _camera_centers(aligned), _camera_centers(reference), atol=1e-6
        )

    def test_same_names_on_other_files_pair_by_name(
        self, seoul_bull_workspace_once, tmp_path
    ):
        # The copy keeps every name but records files the reference does not
        # have, as the same photographs at another resolution would. Every
        # image pairs by name, and the CLI says the files differ.
        reference = SfmrReconstruction.load(seoul_bull_workspace_once)
        other_files = [bytes([i + 1]) * 16 for i in range(reference.image_count)]
        _, target_path = _embedded_copy(
            seoul_bull_workspace_once,
            tmp_path,
            "other_files.sfmr",
            image_file_hashes=other_files,
        )
        output_dir = tmp_path / "aligned"

        result = CliRunner().invoke(
            main,
            [
                "align",
                str(seoul_bull_workspace_once),
                str(target_path),
                "-o",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0, result.output
        assert (
            "images paired: 0 by file hash, 17 by name, 17 of them different files"
        ) in result.output
        first_three = ", ".join(reference.image_names[:3])
        assert (
            f"    Paired by name, different files: {first_three} and 14 more\n"
        ) in result.output
        assert "Successfully aligned: 1/1" in result.output
        aligned = SfmrReconstruction.load(output_dir / target_path.name)
        np.testing.assert_allclose(
            _camera_centers(aligned), _camera_centers(reference), atol=1e-6
        )


# ---------------------------------------------------------------------------
# An input that shares images with several aligned reconstructions
# ---------------------------------------------------------------------------


def _subset_moved(recon, images, axis, degrees, translation, scale):
    """The images ``images`` of ``recon``, moved by a known similarity."""
    rotation = RotQuaternion.from_axis_angle(axis, np.radians(degrees))
    transform = Se3Transform(rotation=rotation, translation=translation, scale=scale)
    return apply_transforms(
        recon,
        [IncludeRangeFilter(RangeExpr(images)), SimilarityTransform(transform)],
    )


class TestAlignInputWithSeveralAlignedNeighbours:
    """The third input shares one image with the reference and four with the
    second input, which is aligned before it. Its alignment uses both."""

    @pytest.fixture(params=["embedded_patches", "sift_files"])
    def truth(self, request):
        if request.param == "embedded_patches":
            return SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        # Its keypoints are inline, so it reads no .sift file.
        return SfmrReconstruction.load(request.getfixturevalue("seoul_bull_sfmr_only"))

    @pytest.mark.parametrize("method", ["points", "cameras"])
    def test_third_input_recovers_its_transform(self, truth, method, monkeypatch):
        reference = apply_transforms(truth, [IncludeRangeFilter(RangeExpr("1-8"))])
        first = _subset_moved(truth, "6-13", [1, 2, 3], 40.0, [3, -2, 1], 1.7)
        second = _subset_moved(truth, "8,11-17", [-2, 1, 0.5], 75.0, [-4, 5, 2], 0.6)
        expected = apply_transforms(truth, [IncludeRangeFilter(RangeExpr("8,11-17"))])

        # Every target's image pairs handed to the point fit, by the names of
        # their two images.
        named_pairs = []
        original = by_points.align_by_points

        def recording(source, targets):
            for target, shared in targets:
                named_pairs.append(
                    sorted(
                        (source.image_names[s], target.image_names[t])
                        for s, t in shared
                    )
                )
            return original(source, targets)

        monkeypatch.setattr(by_points, "align_by_points", recording)

        result = align_reconstructions(
            reference=reference, to_align=[first, second], method=method
        )

        assert result.failures == [None, None]
        aligned = result.aligned[1]
        finite = ~np.asarray(expected.point_is_at_infinity)
        if method == "cameras":
            np.testing.assert_allclose(
                _camera_centers(aligned), _camera_centers(expected), atol=1e-6
            )
            np.testing.assert_allclose(
                aligned.positions[finite], expected.positions[finite], atol=1e-6
            )
        else:
            # The point fit pairs each stored point with its track triangulated
            # through the other's cameras, and a subset's stored points were
            # triangulated from tracks it no longer holds whole, so it lands to
            # within millimetres on a capture two metres across, and within
            # 0.2 % of the distance on the background tens of metres away.
            np.testing.assert_allclose(
                _camera_centers(aligned), _camera_centers(expected), atol=5e-3
            )
            off = np.linalg.norm(
                aligned.positions[finite] - expected.positions[finite], axis=1
            )
            reach = np.linalg.norm(
                expected.positions[finite] - _camera_centers(expected).mean(axis=0),
                axis=1,
            )
            assert np.all(off <= 5e-3 + 2e-3 * reach), off.max()
        if method == "points":
            # The second input's pairs with the reference, then with the first
            # input, each pairing an image with the same image.
            names = expected.image_names
            assert named_pairs[-2:] == [
                [(names[0], names[0])],
                [(n, n) for n in names[:4]],
            ]


class TestPointAlignmentTargetWithNoCorrespondence:
    """A target with no point correspondence adds none and says why; any other
    error fails the alignment."""

    def test_empty_target_adds_none_and_reports_why(self):
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        pairs = [(i, i) for i in range(len(truth.image_names))]
        result = by_points.estimate_alignment_from_points(
            truth, [(truth, []), (truth, pairs)]
        )
        assert result.n_point_correspondences_per_target[0] == 0
        assert result.n_point_correspondences_per_target[1] > 0
        assert (
            result.point_correspondence_errors_per_target[0]
            == "the two reconstructions share no posed images"
        )
        assert result.point_correspondence_errors_per_target[1] is None
        np.testing.assert_allclose(result.transform.scale, 1.0, atol=1e-9)

    def test_no_target_with_a_correspondence_fails_with_each_reason(self):
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        with pytest.raises(ValueError, match="no point correspondences: .*share no"):
            by_points.estimate_alignment_from_points(truth, [(truth, [])])

    def test_other_error_propagates(self):
        truth = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
        pairs = [(i, i) for i in range(len(truth.image_names))]
        # The second target's pairs name an image it does not have.
        with pytest.raises(ValueError, match="past the end"):
            by_points.estimate_alignment_from_points(
                truth, [(truth, pairs), (truth, [(0, 99)])]
            )


# ---------------------------------------------------------------------------
# The camera-pose fit refuses a scale that is not positive
# ---------------------------------------------------------------------------


class TestCameraPoseScale:
    """`estimate_similarity_with_orientations` refuses a fit whose scale is
    zero or negative, as a pair with a wrongly placed part can give."""

    @staticmethod
    def _matches(sign):
        from sfmtool.align.core import ImageMatch

        rng = np.random.default_rng(3)
        centres = rng.normal(size=(6, 3))
        orientation = RotQuaternion.from_axis_angle([0.0, 0.0, 1.0], 0.3)
        return [
            ImageMatch(
                image_name=f"{i}.jpg",
                source_index=i,
                target_index=i,
                source_quat=orientation,
                source_camera_center=c,
                target_quat=orientation,
                target_camera_center=sign * 2.0 * c,
            )
            for i, c in enumerate(centres)
        ]

    def test_cameras_arranged_alike_fit_their_scale(self):
        from sfmtool.align.core import estimate_similarity_with_orientations

        transform = estimate_similarity_with_orientations(self._matches(1.0))
        assert transform.scale == pytest.approx(2.0)

    def test_cameras_that_run_against_each_other_are_refused(self):
        from sfmtool.align.core import (
            NonPositiveScaleError,
            estimate_similarity_with_orientations,
        )

        # The same orientations, but every target centre on the far side of
        # the origin: under the identity rotation the fitted scale is -2.
        with pytest.raises(NonPositiveScaleError, match=r"scale of -2, which is not"):
            estimate_similarity_with_orientations(self._matches(-1.0))

    def test_the_pairwise_alignment_raises_it_as_a_value_error(self):
        # `sfm align --method cameras` reports a ValueError as an input that
        # could not be aligned (`_ALIGNMENT_ERRORS`).
        from sfmtool.align.core import estimate_pairwise_alignment

        with pytest.raises(ValueError, match="not positive"):
            estimate_pairwise_alignment(self._matches(-1.0))
