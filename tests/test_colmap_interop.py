# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for COLMAP interop CLI commands."""

import shutil
import struct

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.camera.cameras import pycolmap_camera_to_intrinsics
from sfmtool.cli import main
from sfmtool.fileio import (
    COLMAP_CAMERA_MODEL_NAMES,
    COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES,
    read_colmap_binary,
)


# =============================================================================
# to-colmap-bin CLI tests
# =============================================================================


class TestToColmapBinCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-bin", "--help"])
        assert result.exit_code == 0
        assert "colmap" in result.output.lower()
        assert "cameras.bin" in result.output

    def test_rejects_non_sfmr(self, tmp_path):
        fake = tmp_path / "test.txt"
        fake.write_text("not sfmr")
        runner = CliRunner()
        result = runner.invoke(
            main, ["to-colmap-bin", str(fake), str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_missing_input(self):
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-bin", "nonexistent.sfmr", "out/"])
        assert result.exit_code != 0


# =============================================================================
# to-colmap-db CLI tests
# =============================================================================


class TestToColmapDbCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-db", "--help"])
        assert result.exit_code == 0
        assert "colmap" in result.output.lower()
        assert "OUTPUT_DB_PATH" in result.output

    def test_rejects_non_sfmr_non_matches(self, tmp_path):
        fake = tmp_path / "test.txt"
        fake.write_text("not valid")
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["to-colmap-db", str(fake), str(tmp_path / "db.db")],
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output or ".matches" in result.output

    def test_missing_input(self):
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-db", "nonexistent.sfmr", "db.db"])
        assert result.exit_code != 0

    def test_matches_without_a_workspace_is_rejected(self, tmp_path):
        """A .matches file whose recorded workspace has no marker, with none
        above it, names the file in the error."""
        from sfmtool.fileio import write_matches

        path = tmp_path / "pairs.matches"
        write_matches(
            path,
            {
                "metadata": {
                    "version": 4,
                    "matching_method": "exhaustive",
                    "matching_tool": "test",
                    "matching_tool_version": "0",
                    "matching_options": {},
                    "workspace": {
                        "absolute_path": str(tmp_path),
                        "relative_path": ".",
                        "contents": {
                            "feature_tool": "opencv",
                            "feature_type": "sift",
                            "feature_options": {},
                            "feature_prefix_dir": "",
                        },
                    },
                    "timestamp": "2026-11-07T10:00:00Z",
                    "image_count": 2,
                    "image_pair_count": 1,
                    "match_count": 1,
                    "has_two_view_geometries": False,
                    "has_clusters": False,
                    "has_cluster_patches": False,
                },
                "image_names": ["a.jpg", "b.jpg"],
                "feature_tool_hashes": np.zeros((2, 16), dtype=np.uint8),
                "sift_content_hashes": np.zeros((2, 16), dtype=np.uint8),
                "feature_counts": np.array([1, 1], dtype=np.uint32),
                "image_dims": np.array([[64, 48], [64, 48]], dtype=np.uint32),
                "image_index_pairs": np.array([[0, 1]], dtype=np.uint32),
                "match_counts": np.array([1], dtype=np.uint32),
                "match_feature_indexes": np.array([[0, 0]], dtype=np.uint32),
                "match_descriptor_distances": np.array([1.0], dtype=np.float32),
                "has_clusters": False,
                "has_cluster_patches": False,
                "has_two_view_geometries": False,
            },
        )

        result = CliRunner().invoke(
            main, ["to-colmap-db", str(path), str(tmp_path / "db.db")]
        )

        assert result.exit_code != 0
        assert f"Cannot resolve workspace for {path}" in result.output

    def test_out_db_required(self, tmp_path):
        fake = tmp_path / "test.sfmr"
        fake.write_bytes(b"fake")
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-db", str(fake)])
        assert result.exit_code != 0


# =============================================================================
# from-colmap-bin CLI tests
# =============================================================================


class TestFromColmapBinCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["from-colmap-bin", "--help"])
        assert result.exit_code == 0
        assert "colmap" in result.output.lower()
        assert "--image-dir" in result.output

    def test_rejects_non_sfmr_output(self, tmp_path):
        colmap_dir = tmp_path / "colmap"
        colmap_dir.mkdir()
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "from-colmap-bin",
                str(colmap_dir),
                "--image-dir",
                str(image_dir),
                "-o",
                str(tmp_path / "output.txt"),
            ],
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_missing_input(self):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "from-colmap-bin",
                "nonexistent_dir/",
                "--image-dir",
                "images/",
                "-o",
                "out.sfmr",
            ],
        )
        assert result.exit_code != 0

    def test_image_dir_required(self, tmp_path):
        colmap_dir = tmp_path / "colmap"
        colmap_dir.mkdir()
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["from-colmap-bin", str(colmap_dir), "-o", "out.sfmr"],
        )
        assert result.exit_code != 0

    def test_a_camera_model_that_is_not_read_is_named(self, tmp_path):
        """The command ends with the reader's message, with no traceback."""
        (tmp_path / "cameras.bin").write_bytes(_cameras_bin(7))
        runner = CliRunner()
        assert runner.invoke(main, ["ws", "init", str(tmp_path)]).exit_code == 0
        result = runner.invoke(
            main,
            [
                "from-colmap-bin",
                str(tmp_path),
                "--image-dir",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.sfmr"),
            ],
        )
        assert result.exit_code == 1
        assert result.output.splitlines()[-1] == (
            "Error: camera 3: sfmtool does not read COLMAP's camera model FOV (ID 7); "
            f"the models it reads are {', '.join(COLMAP_CAMERA_MODEL_NAMES)}"
        )
        assert not (tmp_path / "out.sfmr").exists()


# =============================================================================
# COLMAP camera models that sfmtool does not read
# =============================================================================


def _cameras_bin(model_id: int) -> bytes:
    """A `cameras.bin` of one camera, camera 3, up to its image size. The
    parameters are left out, since a model that is not read ends the read
    before them."""
    return struct.pack("<QIiQQ", 1, 3, model_id, 640, 480)


def _colmap_models() -> dict[str, int]:
    """Every camera model of the installed COLMAP, by name, with its ID."""
    import pycolmap

    members = pycolmap.CameraModelId.__members__
    return {name: int(m) for name, m in members.items() if name != "INVALID"}


class TestUnsupportedCameraModels:
    def test_every_colmap_model_is_read_or_refused_by_name(self):
        """The two lists of the Rust reader are COLMAP's models, in ID order."""
        models = _colmap_models()
        by_id = sorted(models, key=models.get)
        unsupported = COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES
        assert unsupported == ("FOV", "SIMPLE_DIVISION", "DIVISION", "EUCM")
        assert COLMAP_CAMERA_MODEL_NAMES == tuple(
            m for m in by_id if m not in unsupported
        )
        assert unsupported == tuple(m for m in by_id if m in unsupported)

    @pytest.mark.parametrize("model", COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES)
    def test_a_binary_model_and_a_pycolmap_camera_are_refused_alike(
        self, tmp_path, model
    ):
        """The Rust reader, given COLMAP's own ID for the model, names it, and
        the conversion of a pycolmap camera says the same but for the ID."""
        import pycolmap

        model_id = _colmap_models()[model]
        (tmp_path / "cameras.bin").write_bytes(_cameras_bin(model_id))
        with pytest.raises(OSError) as from_file:
            read_colmap_binary(tmp_path)
        what = f"camera 3: sfmtool does not read COLMAP's camera model {model}"
        reads = f"; the models it reads are {', '.join(COLMAP_CAMERA_MODEL_NAMES)}"
        assert str(from_file.value) == f"{what} (ID {model_id}){reads}"

        camera = pycolmap.Camera.create_from_model_name(3, model, 500.0, 640, 480)
        with pytest.raises(ValueError) as from_pycolmap:
            pycolmap_camera_to_intrinsics(camera)
        assert str(from_pycolmap.value) == what + reads

        # A camera that no reconstruction or database holds has no ID to name.
        camera.camera_id = pycolmap.INVALID_CAMERA_ID
        with pytest.raises(ValueError, match="^sfmtool does not read"):
            pycolmap_camera_to_intrinsics(camera)

    def test_a_model_colmap_does_not_define_is_unknown(self, tmp_path):
        import pycolmap

        model_id = max(_colmap_models().values()) + 1
        (tmp_path / "cameras.bin").write_bytes(_cameras_bin(model_id))
        with pytest.raises(OSError) as error:
            read_colmap_binary(tmp_path)
        assert str(error.value) == (
            f"camera 3: unknown COLMAP camera model ID {model_id}"
        )
        with pytest.raises(ValueError, match="^unknown COLMAP camera model INVALID;"):
            pycolmap_camera_to_intrinsics(pycolmap.Camera())


# =============================================================================
# to-colmap-bin E2E test
# =============================================================================


class TestToColmapBinE2E:
    def test_export_reconstruction(self, tmp_path, seoul_bull_workspace):
        """Export a .sfmr to COLMAP binary format."""
        sfmr_path = seoul_bull_workspace

        output_dir = tmp_path / "colmap_output"
        runner = CliRunner()
        result = runner.invoke(main, ["to-colmap-bin", str(sfmr_path), str(output_dir)])
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert (output_dir / "cameras.bin").exists()
        assert (output_dir / "images.bin").exists()
        assert (output_dir / "points3D.bin").exists()

    def test_a_model_in_the_output_directory_is_kept(
        self, tmp_path, seoul_bull_ground_truth_sfmr
    ):
        """A second export into a directory is refused with the first unchanged;
        files that are of no COLMAP model do not matter."""
        output_dir = tmp_path / "colmap_output"
        output_dir.mkdir()
        (output_dir / "database.db").write_bytes(b"a database")
        command = ["to-colmap-bin", str(seoul_bull_ground_truth_sfmr), str(output_dir)]

        def files():
            return {p.name: p.read_bytes() for p in output_dir.iterdir()}

        result = CliRunner().invoke(main, command)
        assert result.exit_code == 0, result.output
        first = files()
        assert len(first) == 6
        assert first["database.db"] == b"a database"

        result = CliRunner().invoke(main, [*command, "-r", "1-5"])
        assert result.exit_code == 1, result.output
        assert (
            "already holds cameras.bin, images.bin, points3D.bin, rigs.bin, "
            "frames.bin. Nothing was written."
        ) in result.output
        assert files() == first

    @pytest.mark.parametrize("name", ["rigs.bin", "points3D.txt", "frames.txt"])
    def test_one_file_of_a_model_is_in_the_way(self, tmp_path, name):
        """Refused before the input is read, which here is no reconstruction."""
        (tmp_path / "in.sfmr").touch()
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / name).write_bytes(b"kept")
        result = CliRunner().invoke(
            main, ["to-colmap-bin", str(tmp_path / "in.sfmr"), str(tmp_path / "out")]
        )
        assert result.exit_code == 1
        assert f"already holds {name}. Nothing was written" in result.output
        assert [p.name for p in (tmp_path / "out").iterdir()] == [name]
        assert (tmp_path / "out" / name).read_bytes() == b"kept"

    def test_points_at_infinity_materialized(self, tmp_path, seoul_bull_workspace):
        """COLMAP binary export materialises w=0 points to finite landmarks."""
        from sfmtool.colmap.io import save_colmap_binary
        from sfmtool.reconstruction import SfmrReconstruction
        from sfmtool.fileio import read_colmap_binary

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        positions_xyzw = recon.positions_xyzw.copy()
        assert len(positions_xyzw) > 0
        # Turn the first point into a point at infinity (w = 0).
        positions_xyzw[0] = [0.0, 0.0, 1.0, 0.0]
        recon = recon.clone_with_changes(positions=positions_xyzw)

        output_dir = tmp_path / "colmap_output"
        save_colmap_binary(recon, output_dir)

        # The exported reconstruction holds only finite COLMAP points.
        data = read_colmap_binary(output_dir)
        positions = np.asarray(data["positions_xyz"])
        assert len(positions) == len(positions_xyzw)
        assert np.all(np.isfinite(positions))

    def test_range_subsets_images_and_keeps_all_points(
        self, tmp_path, seoul_bull_workspace
    ):
        """--range keeps only the requested images but retains every 3D point."""
        from sfmtool.reconstruction import SfmrReconstruction
        from sfmtool.fileio import read_colmap_binary

        sfmr_path = seoul_bull_workspace
        original = SfmrReconstruction.load(sfmr_path)
        original_point_count = len(original.positions)

        output_dir = tmp_path / "colmap_output"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["to-colmap-bin", str(sfmr_path), str(output_dir), "-r", "1-5"],
        )
        assert result.exit_code == 0, f"CLI failed: {result.output}"

        data = read_colmap_binary(output_dir)
        # Five image file numbers (1..5) were requested and all exist.
        assert len(data["image_names"]) == 5
        # All 3D points are kept even though most observations were dropped.
        assert len(data["positions_xyz"]) == original_point_count
        # At least some points have zero surviving observations.
        assert any(c == 0 for c in data["observation_counts"])

    def test_range_with_filter_points_drops_orphans(
        self, tmp_path, seoul_bull_workspace
    ):
        """--filter-points removes 3D points left with no observations."""
        from sfmtool.reconstruction import SfmrReconstruction
        from sfmtool.fileio import read_colmap_binary

        sfmr_path = seoul_bull_workspace
        original = SfmrReconstruction.load(sfmr_path)
        original_point_count = len(original.positions)

        output_dir = tmp_path / "colmap_output"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "to-colmap-bin",
                str(sfmr_path),
                str(output_dir),
                "-r",
                "1-5",
                "--filter-points",
            ],
        )
        assert result.exit_code == 0, f"CLI failed: {result.output}"

        data = read_colmap_binary(output_dir)
        assert len(data["image_names"]) == 5
        # Point cloud shrunk and every surviving point has at least one obs.
        assert len(data["positions_xyz"]) < original_point_count
        assert all(c >= 1 for c in data["observation_counts"])

    def test_filter_points_without_range_errors(self, tmp_path, seoul_bull_workspace):
        """--filter-points without --range is a usage error."""
        sfmr_path = seoul_bull_workspace
        output_dir = tmp_path / "colmap_output"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["to-colmap-bin", str(sfmr_path), str(output_dir), "--filter-points"],
        )
        assert result.exit_code != 0
        assert "--filter-points" in result.output
        assert "--range" in result.output

    def test_range_with_no_matches_errors(self, tmp_path, seoul_bull_workspace):
        """A range that matches no image lists the available file numbers."""
        sfmr_path = seoul_bull_workspace
        output_dir = tmp_path / "colmap_output"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["to-colmap-bin", str(sfmr_path), str(output_dir), "-r", "100-200"],
        )
        assert result.exit_code != 0
        assert "100-200" in result.output
        assert "Available file numbers" in result.output


# =============================================================================
# COLMAP import stores the RMS error
# =============================================================================


class TestBuildMetadataFeatureType:
    """A `.sfmr`'s `workspace.contents.feature_type` is the workspace's own."""

    @staticmethod
    def _recorded_feature_type(tmp_path, workspace_config):
        from sfmtool.colmap.io import build_metadata

        metadata = build_metadata(
            workspace_dir=tmp_path,
            output_path=tmp_path / "out.sfmr",
            workspace_config=workspace_config,
            operation="sfm_solve",
            tool_name="colmap",
            image_count=0,
            point_count=0,
            observation_count=0,
            camera_count=0,
        )
        return metadata["workspace"]["contents"]["feature_type"]

    @pytest.mark.parametrize(
        ("feature_tool", "max_num_features", "expected"),
        [
            ("sfmtool", None, "sift-sfmtool"),
            ("colmap", 4096, "sift-colmap-max4096"),
        ],
    )
    def test_copies_the_workspace_feature_type(
        self, tmp_path, feature_tool, max_num_features, expected
    ):
        from sfmtool._workspace import init_workspace, load_workspace_config

        init_workspace(
            tmp_path, feature_tool=feature_tool, max_num_features=max_num_features
        )
        config = load_workspace_config(tmp_path)
        assert config["feature_type"] == expected
        assert self._recorded_feature_type(tmp_path, config) == expected

    def test_copies_a_type_the_tool_does_not_name(self, tmp_path):
        # A workspace `sfm undistort` writes records a type that
        # `feature_type_for_tool` would not give for its tool.
        from sfmtool._workspace import init_workspace

        config = init_workspace(tmp_path)
        config["feature_type"] = "sift-sfmtool-undistort"
        recorded = self._recorded_feature_type(tmp_path, config)
        assert recorded == "sift-sfmtool-undistort"

    def test_names_the_type_for_a_config_without_one(self, tmp_path):
        from sfmtool._workspace import init_workspace

        config = init_workspace(tmp_path, feature_tool="colmap", max_num_features=4096)
        del config["feature_type"]
        recorded = self._recorded_feature_type(tmp_path, config)
        assert recorded == "sift-colmap-max4096"


class TestColmapImportErrors:
    """A COLMAP import stores each point's RMS reprojection error.

    COLMAP's per-point error is the mean of its observation errors. The model
    written here carries a sentinel in place of it, so a test that read COLMAP's
    value would see the sentinel.
    """

    SENTINEL = 99.0

    def _model_with_sentinel_errors(self, tmp_path, sfmr_path):
        import pycolmap

        from sfmtool.colmap.io import save_colmap_binary
        from sfmtool.reconstruction import SfmrReconstruction

        model_dir = tmp_path / "colmap_model"
        save_colmap_binary(SfmrReconstruction.load(sfmr_path), model_dir)
        model = pycolmap.Reconstruction(str(model_dir))
        for point in model.points3D.values():
            point.error = self.SENTINEL
        model.write(str(model_dir))
        return model_dir, model

    def _metadata(self, sfmr_path, model):
        from sfmtool import load_workspace_config
        from sfmtool.colmap.io import build_metadata

        workspace_dir = sfmr_path.parent
        return build_metadata(
            workspace_dir=workspace_dir,
            output_path=workspace_dir / "imported.sfmr",
            workspace_config=load_workspace_config(workspace_dir),
            operation="import",
            tool_name="colmap",
            image_count=model.num_reg_images(),
            point_count=len(model.points3D),
            observation_count=sum(
                len(p.track.elements) for p in model.points3D.values()
            ),
            camera_count=len(model.cameras),
        )

    def _assert_rms(self, recon):
        from .conftest import per_point_reprojection_error_stats

        stored = np.asarray(recon.rms_reprojection_errors, dtype=np.float64)
        mean, rms = per_point_reprojection_error_stats(recon)
        assert not np.any(stored == np.float32(self.SENTINEL))
        np.testing.assert_allclose(stored, rms, rtol=1e-5, atol=1e-5)
        # The model is one where the two statistics differ, so the check above
        # tells the RMS from the mean.
        assert np.mean(np.abs(rms - mean) > 1e-3) > 0.5

    def test_binary_import_stores_the_rms(self, tmp_path, seoul_bull_workspace):
        from sfmtool.colmap.io import colmap_binary_to_rust_sfmr

        model_dir, model = self._model_with_sentinel_errors(
            tmp_path, seoul_bull_workspace
        )
        recon = colmap_binary_to_rust_sfmr(
            model_dir,
            seoul_bull_workspace.parent / "test_17_image",
            self._metadata(seoul_bull_workspace, model),
            classify_infinity=False,
        )
        self._assert_rms(recon)

    def test_pycolmap_import_stores_the_rms(self, tmp_path, seoul_bull_workspace):
        from sfmtool.colmap.io import pycolmap_to_rust_sfmr

        _, model = self._model_with_sentinel_errors(tmp_path, seoul_bull_workspace)
        recon = pycolmap_to_rust_sfmr(
            model,
            seoul_bull_workspace.parent / "test_17_image",
            self._metadata(seoul_bull_workspace, model),
            classify_infinity=False,
        )
        self._assert_rms(recon)


# =============================================================================
# COLMAP import drops repeat observations
# =============================================================================


class TestColmapImportRepeatObservations:
    """A COLMAP import keeps one observation of each point per image.

    The model written here gives one point a second observation in an image it
    is already seen in, on the unused feature of that image farthest from the
    point's own, so the import keeps the point's own observation.
    """

    def _model(self, tmp_path, sfmr_path):
        import pycolmap

        from sfmtool.colmap.io import save_colmap_binary
        from sfmtool.reconstruction import SfmrReconstruction

        model_dir = tmp_path / "colmap_model"
        save_colmap_binary(SfmrReconstruction.load(sfmr_path), model_dir)
        return pycolmap.Reconstruction(str(model_dir))

    def _import(self, model, sfmr_path):
        from sfmtool import load_workspace_config
        from sfmtool.colmap.io import build_metadata, pycolmap_to_rust_sfmr

        workspace_dir = sfmr_path.parent
        metadata = build_metadata(
            workspace_dir=workspace_dir,
            output_path=workspace_dir / "imported.sfmr",
            workspace_config=load_workspace_config(workspace_dir),
            operation="import",
            tool_name="glomap",
            image_count=model.num_reg_images(),
            point_count=len(model.points3D),
            observation_count=sum(
                len(p.track.elements) for p in model.points3D.values()
            ),
            camera_count=len(model.cameras),
        )
        return pycolmap_to_rust_sfmr(
            model,
            sfmr_path.parent / "test_17_image",
            metadata,
            classify_infinity=False,
        )

    def test_a_repeat_observation_is_dropped_on_import(
        self, tmp_path, seoul_bull_workspace, capsys
    ):
        model = self._model(tmp_path, seoul_bull_workspace)
        clean = self._import(model, seoul_bull_workspace)
        assert "repeat observation" not in capsys.readouterr().out

        pid = min(model.points3D.keys())
        point = model.points3D[pid]
        element = point.track.elements[0]
        image = model.images[element.image_id]
        used = {
            te.point2D_idx
            for p in model.points3D.values()
            for te in p.track.elements
            if te.image_id == element.image_id
        }
        xy = np.array([p2d.xy for p2d in image.points2D])
        distance = np.linalg.norm(xy - xy[element.point2D_idx], axis=1)
        distance[list(used)] = -1.0
        extra = int(np.argmax(distance))
        assert distance[extra] > 10.0
        track = point.track
        track.add_element(element.image_id, extra)
        point.track = track
        assert len(model.points3D[pid].track.elements) == len(point.track.elements)

        recon = self._import(model, seoul_bull_workspace)
        out = capsys.readouterr().out
        assert "Dropped 1 repeat observation(s) from 1 point(s)" in out

        # The import is the clean one: the extra observation went, the point's
        # own stayed, and every column agrees.
        assert recon.observation_count == clean.observation_count
        assert recon.point_count == clean.point_count
        np.testing.assert_array_equal(
            recon.track_image_indexes, clean.track_image_indexes
        )
        np.testing.assert_array_equal(
            recon.track_feature_indexes, clean.track_feature_indexes
        )
        np.testing.assert_array_equal(
            recon.track_point_indexes, clean.track_point_indexes
        )
        np.testing.assert_array_equal(recon.keypoints_xy, clean.keypoints_xy)
        np.testing.assert_allclose(
            recon.rms_reprojection_errors, clean.rms_reprojection_errors
        )


# =============================================================================
# COLMAP import puts images in the image name order
# =============================================================================


def test_pycolmap_import_lists_images_in_the_image_name_order(
    tmp_path, seoul_bull_workspace
):
    """The model's images are renamed to frames whose numbers outgrow their
    zero padding, in an order that is neither their COLMAP IDs' nor plain
    name order, and the import lists them in the image name order, each with
    the pose it has under its real name."""
    import pycolmap

    import sfmtool.colmap.io as colmap_io
    from sfmtool import load_workspace_config
    from sfmtool.colmap.io import build_metadata, save_colmap_binary
    from sfmtool.reconstruction import SfmrReconstruction

    model_dir = tmp_path / "colmap_model"
    save_colmap_binary(SfmrReconstruction.load(seoul_bull_workspace), model_dir)
    model = pycolmap.Reconstruction(str(model_dir))
    workspace_dir = seoul_bull_workspace.parent
    metadata = build_metadata(
        workspace_dir=workspace_dir,
        output_path=workspace_dir / "imported.sfmr",
        workspace_config=load_workspace_config(workspace_dir),
        operation="import",
        tool_name="glomap",
        image_count=model.num_reg_images(),
        point_count=len(model.points3D),
        observation_count=sum(len(p.track.elements) for p in model.points3D.values()),
        camera_count=len(model.cameras),
    )

    def import_model():
        return colmap_io.pycolmap_to_rust_sfmr(
            model, workspace_dir / "test_17_image", metadata, classify_infinity=False
        )

    clean = import_model()
    clean_index = {name: i for i, name in enumerate(clean.image_names)}

    numbers = [10001, 9999, 1018, 10000, 7, 99998, 100000, 12]
    numbers += [20000 + k for k in range(len(model.images) - len(numbers))]
    real_name = {}
    for image_id, number in zip(sorted(model.images), numbers):
        image = model.images[image_id]
        directory, _, _ = image.name.rpartition("/")
        new = f"{directory}/f_{number}.jpg" if directory else f"f_{number}.jpg"
        real_name[new] = image.name
        image.name = new

    # The renamed images and their `.sift` files, copied beside the real ones.
    image_dir = workspace_dir / "test_17_image"
    for new, old in real_name.items():
        new_file = new.rpartition("/")[2]
        old_file = old.rpartition("/")[2]
        shutil.copy(image_dir / old_file, image_dir / new_file)
        for sift in image_dir.glob(f"features/*/{old_file}.sift"):
            shutil.copy(sift, sift.with_name(f"{new_file}.sift"))

    recon = import_model()

    names = list(recon.image_names)
    assert [int(n.rpartition("/")[2][2:-4]) for n in names] == sorted(numbers)
    assert names != sorted(names)
    quaternions = np.asarray(recon.quaternions_wxyz)
    translations = np.asarray(recon.translations)
    for i, name in enumerate(names):
        j = clean_index[real_name[name]]
        np.testing.assert_array_equal(quaternions[i], clean.quaternions_wxyz[j])
        np.testing.assert_array_equal(translations[i], clean.translations[j])
