# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `sfm to-nerfstudio`: core helpers and end-to-end CLI."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool._filenames import find_files
from sfmtool._to_nerfstudio import (
    _APPLIED_TRANSFORM_3x4,
    apply_transform_to_points,
    frame_transform_matrix,
    write_sparse_ply,
)
from sfmtool.cli import main
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.workspace import PHOTOGRAPH_EXTENSIONS

from .conftest import file_bytes, picture_bytes


class TestFrameTransformMatrix:
    def test_identity_pose_yields_identity(self):
        """Identity cam-from-world inverts to identity world-from-cam.

        The canonical .sfmr is already OpenGL-camera / Z-up-world, so there is
        no axis flip and the applied_transform is the identity: the result is
        the identity matrix.
        """
        q = np.array([1.0, 0.0, 0.0, 0.0])  # identity wxyz
        t = np.zeros(3)
        m = frame_transform_matrix(q, t)
        assert m.shape == (4, 4)
        np.testing.assert_array_almost_equal(m, np.eye(4))
        # applied_transform is the identity 3x4.
        np.testing.assert_array_almost_equal(_APPLIED_TRANSFORM_3x4, np.eye(3, 4))

    def test_translation_only_pose(self):
        """A translation in cam-from-world flips sign in world-from-cam, with no
        further remapping (identity applied_transform)."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        t = np.array([1.0, 2.0, 3.0])  # cam_from_world translation
        m = frame_transform_matrix(q, t)

        # world_from_cam translation = -R^T @ t = -t (since R = I).
        np.testing.assert_array_almost_equal(m[:3, 3], -t)


class TestApplyTransformToPoints:
    def test_identity_passthrough(self):
        """The canonical world is already Z-up, so points pass through unchanged."""
        pts = np.array([[1.0, 2.0, 3.0]])
        out = apply_transform_to_points(pts)
        np.testing.assert_array_almost_equal(out, [[1.0, 2.0, 3.0]])

    def test_empty_input(self):
        out = apply_transform_to_points(np.zeros((0, 3)))
        assert out.shape == (0, 3)


class TestWriteSparsePly:
    def test_header_and_count(self, tmp_path):
        pts = np.array([[1.5, 2.5, 3.5], [-1.0, 0.0, 1.0]])
        cols = np.array([[10, 20, 30], [255, 0, 128]], dtype=np.uint8)
        out = tmp_path / "x.ply"
        write_sparse_ply(out, pts, cols)
        text = out.read_text(encoding="ascii")
        lines = text.splitlines()
        assert lines[0] == "ply"
        assert lines[1] == "format ascii 1.0"
        assert lines[2] == "element vertex 2"
        assert "end_header" in lines
        # 10 header lines (ply, format, element, 6 properties, end_header)
        # + 2 data lines = 12 total
        assert len(lines) == 12
        assert lines[10] == "1.500000 2.500000 3.500000 10 20 30"
        assert lines[11] == "-1.000000 0.000000 1.000000 255 0 128"

    def test_shape_mismatch_raises(self, tmp_path):
        with pytest.raises(ValueError):
            write_sparse_ply(
                tmp_path / "bad.ply",
                np.zeros((3, 3)),
                np.zeros((2, 3), dtype=np.uint8),
            )


def _undistort_to_pinhole(sfmr_path: Path, output_dir: Path) -> Path:
    """Run `sfm undistort` into the empty `output_dir` and return the path to
    the pinhole .sfmr it writes."""
    runner = CliRunner()
    result = runner.invoke(main, ["undistort", str(sfmr_path), "-o", str(output_dir)])
    assert result.exit_code == 0, f"undistort failed: {result.output}"
    pinhole = output_dir / "sfmr" / "undistorted.sfmr"
    assert pinhole.exists(), f"undistort did not produce {pinhole}"
    return pinhole


@pytest.fixture(scope="session")
def pinhole_sfmr_17_images_once(seoul_bull_workspace_once, tmp_path_factory) -> Path:
    """Session-scoped pinhole .sfmr (undistort runs once for the whole suite), in
    a directory of its own, so the session's source workspace, which other tests
    copy, stays as it was built."""
    return _undistort_to_pinhole(
        seoul_bull_workspace_once, tmp_path_factory.mktemp("pinhole_workspace_once")
    )


@pytest.fixture
def pinhole_sfmr_17_images(pinhole_sfmr_17_images_once, tmp_path_factory) -> Path:
    """Per-test isolated copy of the pinhole .sfmr workspace."""
    source_workspace = pinhole_sfmr_17_images_once.parent.parent
    dest = tmp_path_factory.mktemp("pinhole_workspace")
    shutil.copytree(source_workspace, dest, dirs_exist_ok=True)
    return dest / "sfmr" / pinhole_sfmr_17_images_once.name


class TestToNerfstudioCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["to-nerfstudio", "--help"])
        assert result.exit_code == 0
        assert "Nerfstudio" in result.output
        assert "--num-downscales" in result.output

    def test_non_sfmr_rejected(self, tmp_path):
        bad = tmp_path / "not_a_recon.txt"
        bad.write_bytes(b"x")
        runner = CliRunner()
        result = runner.invoke(main, ["to-nerfstudio", str(bad)])
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_missing_input_errors(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(main, ["to-nerfstudio", str(tmp_path / "missing.sfmr")])
        assert result.exit_code != 0

    def test_distorted_input_rejected(self, seoul_bull_workspace, tmp_path):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(seoul_bull_workspace),
                str(tmp_path / "ns_out"),
            ],
        )
        assert result.exit_code != 0
        assert (
            "distortion" in result.output.lower()
            or "undistort" in result.output.lower()
        )


class TestToNerfstudioE2E:
    def test_basic_output_layout(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output

        # One line per image, in order, printed from the progress handler.
        names = SfmrReconstruction.load(pinhole_sfmr_17_images).image_names
        n = len(names)
        image_lines = [
            line for line in result.output.splitlines() if line.startswith("  [")
        ]
        assert image_lines == [
            f"  [{i + 1}/{n}] {name}" for i, name in enumerate(names)
        ]

        assert (out / "transforms.json").exists()
        assert (out / "sparse_pc.ply").exists()
        assert (out / "images").is_dir()
        assert (out / "images_2").is_dir()
        assert (out / "images_4").is_dir()
        assert not (out / "images_8").exists()
        assert not (out / "sparse").exists()  # --include-colmap not set

        # A search of a directory above the dataset takes none of its images.
        found = find_files([tmp_path], extensions=PHOTOGRAPH_EXTENSIONS)
        assert (found.paths, found.left_out.total()) == ([], 3 * n)

    def test_transforms_json_schema(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "0",
            ],
        )
        assert result.exit_code == 0, result.output

        with open(out / "transforms.json") as f:
            data = json.load(f)

        # Single-camera reconstruction hoists intrinsics.
        for key in (
            "w",
            "h",
            "fl_x",
            "fl_y",
            "cx",
            "cy",
            "k1",
            "k2",
            "p1",
            "p2",
            "camera_model",
        ):
            assert key in data, f"missing top-level key: {key}"
        assert data["camera_model"] == "OPENCV"
        assert data["k1"] == 0.0 and data["k2"] == 0.0
        assert data["p1"] == 0.0 and data["p2"] == 0.0

        # applied_transform always present
        applied = data["applied_transform"]
        assert len(applied) == 3 and len(applied[0]) == 4
        assert data["ply_file_path"] == "sparse_pc.ply"

        # frames have expected fields and 1-based contiguous colmap_im_id
        frames = data["frames"]
        assert len(frames) == 17
        for i, frame in enumerate(frames):
            assert frame["colmap_im_id"] == i + 1
            assert frame["file_path"].startswith("images/")
            mat = frame["transform_matrix"]
            assert len(mat) == 4 and len(mat[0]) == 4
            assert mat[3] == [0, 0, 0, 1]

    def test_image_files_present(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "1",
            ],
        )
        assert result.exit_code == 0, result.output

        with open(out / "transforms.json") as f:
            data = json.load(f)

        for frame in data["frames"]:
            full = out / frame["file_path"]
            assert full.exists(), f"missing original image: {full}"
            base = Path(frame["file_path"]).name
            assert (out / "images_2" / base).exists()

        # The downscaled level keeps the original's colour: a red/blue swap
        # between the read and the write would move the red and blue means
        # apart by their difference, which the precondition makes large.
        from sfmtool.fileio import read_image_rgb

        base = Path(data["frames"][0]["file_path"]).name
        original = read_image_rgb(out / data["frames"][0]["file_path"])
        level = read_image_rgb(out / "images_2" / base)
        original_mean = original.reshape(-1, 3).mean(axis=0)
        level_mean = level.reshape(-1, 3).mean(axis=0)
        assert abs(original_mean[0] - original_mean[2]) > 10, original_mean
        np.testing.assert_allclose(level_mean, original_mean, atol=2.0)

    def test_ply_has_header_and_vertices(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "0",
            ],
        )
        assert result.exit_code == 0, result.output

        text = (out / "sparse_pc.ply").read_text(encoding="ascii")
        lines = text.splitlines()
        assert lines[0] == "ply"
        assert lines[1] == "format ascii 1.0"
        # element vertex N
        vertex_line = next(line for line in lines if line.startswith("element vertex "))
        n = int(vertex_line.split()[-1])
        assert n > 0
        # header is 10 lines; total = 10 + n
        assert len(lines) == 10 + n

    def test_range_filters_frames(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "0",
                "-r",
                "1-5",
            ],
        )
        assert result.exit_code == 0, result.output

        with open(out / "transforms.json") as f:
            data = json.load(f)

        # Only the five matching images should be exported.
        frames = data["frames"]
        assert len(frames) == 5

        images_dir = out / "images"
        assert sum(1 for _ in images_dir.iterdir()) == 5
        for frame in frames:
            assert (out / frame["file_path"]).exists()

    def test_named_image_list_filters_frames(self, pinhole_sfmr_17_images, tmp_path):
        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        lists_path = Path(recon.workspace_dir) / ".sfm-named-image-lists.json"
        lists_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "named_image_lists": {
                        "first": [
                            {
                                "pattern": "**/seoul_bull_sculpture_%02d.jpg",
                                "range": "1-4",
                            }
                        ]
                    },
                }
            )
        )
        out = tmp_path / "ns_dataset"
        result = CliRunner().invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "0",
                "-r",
                "first",
                "-r",
                "2-4",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "keeping 3 of 17 images" in result.output
        with open(out / "transforms.json") as f:
            data = json.load(f)
        assert len(data["frames"]) == 3

    def test_range_with_no_matches_errors(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "-r",
                "100-200",
            ],
        )
        assert result.exit_code != 0
        assert "100-200" in result.output
        assert "Available file numbers" in result.output

    def test_filter_points_without_range_errors(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--filter-points",
            ],
        )
        assert result.exit_code != 0
        assert "--filter-points" in result.output
        assert "--range" in result.output

    def test_include_colmap_writes_sparse(self, pinhole_sfmr_17_images, tmp_path):
        out = tmp_path / "ns_dataset"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-nerfstudio",
                str(pinhole_sfmr_17_images),
                str(out),
                "--num-downscales",
                "0",
                "--include-colmap",
            ],
        )
        assert result.exit_code == 0, result.output

        sparse = out / "sparse"
        assert sparse.is_dir()
        assert (sparse / "cameras.bin").exists()
        assert (sparse / "images.bin").exists()
        assert (sparse / "points3D.bin").exists()

    def test_point_at_infinity_is_written_at_a_finite_depth(
        self, pinhole_sfmr_17_images, tmp_path, capsys
    ):
        """A ``w = 0`` point's PLY vertex is the materialised finite point, as
        the COLMAP export writes it, not its unit direction."""
        from sfmtool._to_nerfstudio import export_to_nerfstudio

        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        xyzw = recon.positions_xyzw.copy()
        direction = np.array([0.0, 0.0, -1.0])
        xyzw[0] = [*direction, 0.0]
        recon = recon.clone_with_changes(positions=xyzw)
        expected = np.asarray(recon.materialize_points_at_infinity().positions)

        out = tmp_path / "ns_dataset"
        export_to_nerfstudio(recon, out, num_downscales=0)

        lines = (out / "sparse_pc.ply").read_text(encoding="ascii").splitlines()
        body = lines[lines.index("end_header") + 1 :]
        assert len(body) == recon.point_count
        written = np.array([float(v) for v in body[0].split()[:3]])
        np.testing.assert_allclose(written, expected[0], rtol=1e-6, atol=1e-5)
        assert np.linalg.norm(written) > 10.0
        assert "Nerfstudio export: materializing 1 point(s)" in capsys.readouterr().out


class TestOutputDirectoryIsNewOrEmpty:
    @pytest.mark.parametrize("place", ["workspace", "unrelated"])
    def test_a_directory_that_holds_files_is_refused(
        self, pinhole_sfmr_17_images, tmp_path, place
    ):
        """Neither the reconstruction's workspace, whose ``images/`` holds the
        photographs, nor a directory with files of the names an export writes
        is written to: every file keeps its bytes."""
        workspace = pinhole_sfmr_17_images.parent.parent
        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        names = [f"images/{Path(n).name}" for n in recon.image_names]
        if place == "workspace":
            # The photographs in images/, where the export would put its copies.
            (workspace / Path(recon.image_names[0]).parent).rename(workspace / "images")
            recon.clone_with_changes(image_names=names).save(pinhole_sfmr_17_images)
            out = workspace
        else:
            out = tmp_path / "other"
            for name in (names[0], f"images_2/{Path(names[0]).name}"):
                (out / name).parent.mkdir(parents=True)
                (out / name).write_bytes(b"another photograph")
            (out / "transforms.json").write_bytes(b"other transforms")
        before = file_bytes(out)
        assert names[0] in before

        result = CliRunner().invoke(
            main, ["to-nerfstudio", str(pinhole_sfmr_17_images), str(out)]
        )

        assert file_bytes(out) == before
        assert result.exit_code == 1
        assert f"The output directory {out} is not empty: it holds " in result.output
        assert "Give another directory as OUTPUT_DIR" in result.output

    def test_an_interrupted_and_a_finished_export_are_refused_until_deleted(
        self, pinhole_sfmr_17_images, tmp_path
    ):
        """An existing empty directory is written to. What an export leaves
        there, interrupted or finished, is refused by the next one."""
        from sfmtool._to_nerfstudio import export_to_nerfstudio

        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        recon = recon.subset_by_image_indices(np.arange(2, dtype=np.uint32))
        out = tmp_path / "ns"
        out.mkdir()

        def cancel_after_one(event):
            if isinstance(event, Event.Count):
                progress.cancel()

        progress = Progress(on_event=cancel_after_one)
        with pytest.raises(InterruptedError):
            export_to_nerfstudio(recon, out, num_downscales=0, progress=progress)
        interrupted = file_bytes(out)
        assert list(picture_bytes(out)) == [f"images/{Path(recon.image_names[0]).name}"]
        with pytest.raises(ValueError, match="photographs, images/. Nothing was wri"):
            export_to_nerfstudio(recon, out, num_downscales=0)
        assert file_bytes(out) == interrupted

        shutil.rmtree(out)
        export_to_nerfstudio(recon, out, num_downscales=0)
        finished = file_bytes(out)
        # Two images, transforms.json and sparse_pc.ply, beside the marker.
        assert len(picture_bytes(out)) == 4
        with pytest.raises(ValueError, match="earlier or interrupted run"):
            export_to_nerfstudio(recon, out, num_downscales=1)
        assert file_bytes(out) == finished

    @pytest.mark.parametrize("second", ["b/x.jpg", "b/X.JPG"])
    def test_two_images_of_one_file_name_are_refused_before_writing(
        self, pinhole_sfmr_17_images, tmp_path, second
    ):
        """Names that differ only in letter case too, on every file system. The
        refusal leaves no directory, which the next run would refuse."""
        from sfmtool._to_nerfstudio import export_to_nerfstudio

        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        recon = recon.subset_by_image_indices(np.arange(2, dtype=np.uint32))
        recon = recon.clone_with_changes(image_names=["a/x.jpg", second])
        with pytest.raises(ValueError, match=f"images 'a/x.jpg' and '{second}' are"):
            export_to_nerfstudio(recon, tmp_path / "ns")
        assert not (tmp_path / "ns").exists()


class TestExportProgress:
    """``export_to_nerfstudio`` reports into the ``Progress`` it is given."""

    @staticmethod
    def _three_images(pinhole_sfmr_17_images):
        recon = SfmrReconstruction.load(pinhole_sfmr_17_images)
        return recon.subset_by_image_indices(np.arange(3, dtype=np.uint32))

    def test_a_phase_and_a_count_per_image(self, pinhole_sfmr_17_images, tmp_path):
        """Each image gets a phase named by it, and after it a count of the
        ``images`` placed."""
        from sfmtool._to_nerfstudio import export_to_nerfstudio

        recon = self._three_images(pinhole_sfmr_17_images)
        events = []

        def record(event):
            match event:
                case Event.Leave(phase=name, depth=0):
                    events.append(("phase", name))
                case Event.Count(done=done, total=total, unit="images"):
                    events.append(("count", done, total))

        export_to_nerfstudio(
            recon,
            tmp_path / "ns",
            num_downscales=0,
            progress=Progress(on_event=record),
        )

        expected = []
        for i, name in enumerate(recon.image_names):
            expected += [("phase", name), ("count", i + 1, 3)]
        assert events == expected

    def test_a_cancel_stops_the_export_before_the_next_image(
        self, pinhole_sfmr_17_images, tmp_path
    ):
        """A cancel after the second image's count stops the export with
        InterruptedError before the third image is placed or transforms.json
        is written."""
        from sfmtool._to_nerfstudio import export_to_nerfstudio

        recon = self._three_images(pinhole_sfmr_17_images)
        progress = None

        def cancel_after_two(event):
            match event:
                case Event.Count(done=2, unit="images"):
                    progress.cancel()

        progress = Progress(on_event=cancel_after_two)
        out = tmp_path / "ns"
        with pytest.raises(InterruptedError):
            export_to_nerfstudio(recon, out, num_downscales=0, progress=progress)

        placed = sorted(p.name for p in (out / "images").iterdir())
        assert placed == sorted(Path(n).name for n in recon.image_names[:2])
        assert not (out / "transforms.json").exists()
