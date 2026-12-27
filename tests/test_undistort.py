# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for image undistortion functionality."""

import json
import re
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.fileio import (
    image_has_alpha,
    read_image_rgb,
    read_image_rgba,
    read_sfmr,
    write_image_rgb,
    write_sfmr,
)
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.sift.file import get_sift_path_for_image
from sfmtool.fileio import SiftFile
from sfmtool.flow import WarpMap
from sfmtool._undistort_images import (
    _features_in_frame,
    undistort_reconstruction_images,
)
from sfmtool import load_workspace_config
from sfmtool.cli import main
from sfmtool.progress import Event, Progress


# =============================================================================
# CLI tests
# =============================================================================


class TestFeaturesInFrame:
    def test_edge_is_tested_at_stored_precision(self):
        """A position that rounds onto the edge in float32 is dropped."""
        width, height = 270, 480
        just_inside_x = 269.999995
        just_inside_y = 479.99999
        # The premise: inside in float64, on the edge once stored as float32.
        assert just_inside_x < width and np.float32(just_inside_x) == width
        assert just_inside_y < height and np.float32(just_inside_y) == height
        positions = np.array(
            [
                [just_inside_x, 10.0],
                [10.0, just_inside_y],
                [269.9, 479.9],
                [0.0, 0.0],
                [-1e-9, 10.0],
            ]
        )

        keep, kept = _features_in_frame(positions, width, height)

        np.testing.assert_array_equal(keep, [False, False, True, True, False])
        assert kept.dtype == np.float32
        np.testing.assert_array_equal(kept, positions[[2, 3]].astype(np.float32))
        assert np.all(kept[:, 0] < width) and np.all(kept[:, 1] < height)


class TestUndistortCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["undistort", "--help"])
        assert result.exit_code == 0
        assert "Undistort all images" in result.output
        assert "--fit" in result.output

    def test_non_sfmr_rejected(self, tmp_path):
        recon = tmp_path / "recon.txt"
        recon.write_bytes(b"fake")
        runner = CliRunner()
        result = runner.invoke(main, ["undistort", str(recon)])
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_missing_file_errors(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(main, ["undistort", str(tmp_path / "nonexistent.sfmr")])
        assert result.exit_code != 0

    def test_an_embedded_patches_reconstruction_is_refused_before_any_output(
        self, seoul_bull_ground_truth_sfmr, tmp_path
    ):
        output_dir = tmp_path / "undistorted"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["undistort", str(seoul_bull_ground_truth_sfmr), "-o", str(output_dir)],
        )
        assert result.exit_code == 1
        assert (
            "The reconstruction is an embedded_patches reconstruction" in result.output
        )
        assert "needs a sift_files reconstruction" in result.output
        assert "Undistorting" not in result.output
        assert not output_dir.exists()


# =============================================================================
# Helper: run undistort and return all outputs
# =============================================================================


class _Undistortion(NamedTuple):
    """Everything one undistort run produced, with the source it read."""

    source_sfmr: Path
    recon: SfmrReconstruction
    image_count: int
    output_dir: Path
    sfmr_out_path: str | None
    undistorted_recon: SfmrReconstruction | None
    image_phases: tuple
    image_counts: tuple

    def outputs(self):
        """(recon, output_dir, sfmr_out_path, undistorted_recon), as
        :func:`_run_undistort` returns them."""
        return self.recon, self.output_dir, self.sfmr_out_path, self.undistorted_recon


def _run_undistort(sfmr_path, tmp_path, fit="inside", images=None, **kwargs):
    """Run undistort and return (recon, output_dir, sfmr_path, undistorted_recon)."""
    return _undistort(sfmr_path, tmp_path, fit=fit, images=images, **kwargs).outputs()


def _undistort(sfmr_path, tmp_path, fit="inside", images=None, **kwargs):
    """Run undistort into ``tmp_path / "undistorted"``, recording the image
    phases (name and note) and the ``images`` counts its progress reports.

    With ``images``, only those image indexes of the reconstruction are
    undistorted, in that order.
    """
    from sfmtool.workspace import find_workspace_for_path

    recon = SfmrReconstruction.load(sfmr_path)
    if images is not None:
        recon = recon.subset_by_image_indices(np.asarray(images, dtype=np.uint32))
    output_dir = tmp_path / "undistorted"
    image_phases = []
    image_counts = []

    def record(event):
        match event:
            case Event.Leave(phase=name, depth=0, note=str(note)):
                image_phases.append((name, note))
            case Event.Count(done=done, total=total, unit="images"):
                image_counts.append((done, total))

    source_workspace_dir = find_workspace_for_path(sfmr_path)
    source_sfmr_path = None
    if source_workspace_dir is not None:
        try:
            source_sfmr_path = (
                sfmr_path.resolve()
                .relative_to(source_workspace_dir.resolve())
                .as_posix()
            )
        except ValueError:
            source_sfmr_path = sfmr_path.name

    image_count, output_dir_str, sfmr_out_path = undistort_reconstruction_images(
        recon=recon,
        output_dir=output_dir,
        fit=fit,
        source_sfmr_path=source_sfmr_path,
        progress=Progress(on_event=record),
        **kwargs,
    )

    output_dir_path = Path(output_dir_str)
    undistorted_recon = None
    if sfmr_out_path:
        undistorted_recon = SfmrReconstruction.load(Path(sfmr_out_path))

    return _Undistortion(
        source_sfmr=sfmr_path,
        recon=recon,
        image_count=image_count,
        output_dir=output_dir_path,
        sfmr_out_path=sfmr_out_path,
        undistorted_recon=undistorted_recon,
        image_phases=tuple(image_phases),
        image_counts=tuple(image_counts),
    )


def _undistort_a_private_copy(seoul_bull_workspace_once, tmp_path_factory, fit):
    """Undistort a copy of the session workspace made for this run alone, so
    nothing the run writes lands in the session's directory."""
    source = seoul_bull_workspace_once
    workspace_dir = tmp_path_factory.mktemp(f"undistort_source_{fit}")
    shutil.copytree(source.parent, workspace_dir, dirs_exist_ok=True)
    return _undistort(
        workspace_dir / source.name,
        tmp_path_factory.mktemp(f"undistort_output_{fit}"),
        fit=fit,
    )


@pytest.fixture(scope="module")
def undistorted_inside(seoul_bull_workspace_once, tmp_path_factory) -> _Undistortion:
    """One default undistort (``fit="inside"``) of the seoul_bull workspace,
    built once for the tests that only read its outputs. Read it; do not
    modify it, its source workspace or its output directory."""
    return _undistort_a_private_copy(
        seoul_bull_workspace_once, tmp_path_factory, "inside"
    )


@pytest.fixture(scope="module")
def undistorted_outside(seoul_bull_workspace_once, tmp_path_factory) -> _Undistortion:
    """As :func:`undistorted_inside`, with ``fit="outside"``."""
    return _undistort_a_private_copy(
        seoul_bull_workspace_once, tmp_path_factory, "outside"
    )


# =============================================================================
# The output directory is new or empty
# =============================================================================


def _files(root: Path) -> dict[str, bytes]:
    """The bytes of every file below ``root``, by its path relative to it."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def _link_dir(target: Path, link: Path) -> None:
    """A directory link at ``link``: a junction on Windows, which needs no
    privilege, and a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


class TestOutputDirectoryIsNewOrEmpty:
    @pytest.mark.parametrize(
        "spelling", ["workspace", "link", "letter case", "parent reference", "images"]
    )
    def test_the_source_workspace_is_refused(
        self, seoul_bull_workspace, tmp_path, spelling
    ):
        """No spelling of the source workspace, nor its image directory, is
        written to: every file in the workspace keeps its bytes."""
        workspace = seoul_bull_workspace.parent
        if spelling == "workspace":
            output_dir = workspace
        elif spelling == "link":
            output_dir = tmp_path / "link"
            _link_dir(workspace, output_dir)
        elif spelling == "letter case":
            output_dir = workspace.with_name(workspace.name.upper())
            if not output_dir.exists():
                pytest.skip("the file system tells letter case apart")
        elif spelling == "parent reference":
            output_dir = workspace / "test_17_image" / ".."
        else:
            output_dir = workspace / "test_17_image"
        before = _files(workspace)

        result = CliRunner().invoke(
            main, ["undistort", str(seoul_bull_workspace), "-o", str(output_dir)]
        )

        assert _files(workspace) == before
        assert result.exit_code == 1
        assert f"The output directory {output_dir} is not empty" in result.output
        held = "seoul_bull_sculpture_01.jpg" if spelling == "images" else "matches/"
        assert held in result.output
        assert "Nothing was written" in result.output

    def test_unrelated_photographs_of_the_same_names_are_refused(
        self, seoul_bull_workspace, tmp_path
    ):
        """A directory outside the workspace whose one file has the name of an
        output image is refused, and the file kept."""
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        recon = recon.subset_by_image_indices(np.array([0], dtype=np.uint32))
        name = recon.image_names[0]
        photograph = tmp_path / "other" / name
        photograph.parent.mkdir(parents=True)
        photograph.write_bytes(b"another photograph")

        with pytest.raises(ValueError, match="is not empty: it holds test_17_image/"):
            undistort_reconstruction_images(recon, tmp_path / "other")

        assert _files(tmp_path / "other") == {name: b"another photograph"}

    def test_a_file_is_refused(self, seoul_bull_workspace, tmp_path):
        (tmp_path / "undistorted").write_bytes(b"a file")
        with pytest.raises(ValueError, match="undistorted is a file"):
            _run_undistort(seoul_bull_workspace, tmp_path, images=[0])
        assert _files(tmp_path) == {"undistorted": b"a file"}

    def test_an_interrupted_and_a_finished_output_are_refused_until_deleted(
        self, seoul_bull_workspace, tmp_path
    ):
        """An existing empty directory is written to. What a run leaves there,
        interrupted after its first image or finished, is refused by the next
        run, which writes again once the directory is deleted."""
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        recon = recon.subset_by_image_indices(np.array([0, 1], dtype=np.uint32))
        output_dir = tmp_path / "undistorted"
        output_dir.mkdir()

        def cancel_after_one(event):
            if isinstance(event, Event.Count):
                progress.cancel()

        progress = Progress(on_event=cancel_after_one)
        with pytest.raises(InterruptedError):
            undistort_reconstruction_images(recon, output_dir, progress=progress)
        interrupted = _files(output_dir)
        assert recon.image_names[0] in interrupted
        assert recon.image_names[1] not in interrupted
        with pytest.raises(ValueError, match="earlier or interrupted run"):
            undistort_reconstruction_images(recon, output_dir)
        assert _files(output_dir) == interrupted

        shutil.rmtree(output_dir)
        undistort_reconstruction_images(recon, output_dir)
        finished = _files(output_dir)
        assert {*recon.image_names, ".sfm-workspace.json"} <= finished.keys()
        with pytest.raises(ValueError, match="holds .sfm-workspace.json, sfmr/, "):
            undistort_reconstruction_images(recon, output_dir, fit="outside")
        assert _files(output_dir) == finished


# =============================================================================
# Core undistortion tests (updated for 3-tuple return)
# =============================================================================


class TestUndistortReconstructionImages:
    def test_basic_undistortion(self, undistorted_inside):
        """Test undistorting images from a reconstruction."""
        recon = undistorted_inside.recon
        image_count = undistorted_inside.image_count
        sfmr_out_path = undistorted_inside.sfmr_out_path

        output_dir_path = undistorted_inside.output_dir
        assert output_dir_path.exists()
        assert image_count > 0

        # Verify .sfmr was created and is loadable
        assert sfmr_out_path is not None
        undist_recon = SfmrReconstruction.load(Path(sfmr_out_path))

        assert undist_recon.camera_count > 0
        assert undist_recon.image_count == image_count

        # Verify all cameras are PINHOLE (distortion removed)
        for cam in undist_recon.cameras:
            assert cam.model == "PINHOLE", (
                f"Expected PINHOLE model after undistortion, got {cam.model}"
            )

        # Verify camera indexes are valid
        cam_idxs = np.asarray(undist_recon.camera_indexes)
        assert np.all(cam_idxs < undist_recon.camera_count)

        # Verify each image file was written at the size of its camera in the
        # output .sfmr
        undist_cameras = undist_recon.cameras
        assert undist_recon.image_names == recon.image_names
        for image_name, cam_idx in zip(undist_recon.image_names, cam_idxs):
            undistorted_path = output_dir_path / image_name
            assert undistorted_path.exists(), f"Missing undistorted image: {image_name}"

            img = read_image_rgb(undistorted_path)
            cam = undist_cameras[cam_idx]
            assert img.shape[:2] == (cam.height, cam.width), image_name

    def test_fit_outside(self, undistorted_outside):
        """Test undistortion with fit=outside produces valid output."""
        image_count = undistorted_outside.image_count
        sfmr_out_path = undistorted_outside.sfmr_out_path

        assert image_count > 0
        assert sfmr_out_path is not None

        undist_recon = SfmrReconstruction.load(Path(sfmr_out_path))
        for cam in undist_recon.cameras:
            assert cam.model == "PINHOLE"

    def test_copied_output_resolves_its_workspace_to_the_copy(
        self, undistorted_inside, tmp_path
    ):
        """The .sfmr records the path from ``sfmr/`` up to the output
        directory, so a copy of the whole output finds its workspace in the
        copy rather than through the absolute path to the original."""
        output_dir = undistorted_inside.output_dir
        workspace = undistorted_inside.undistorted_recon.metadata()["workspace"]
        assert workspace["relative_path"] == ".."

        copy_dir = tmp_path / "moved"
        shutil.copytree(output_dir, copy_dir)
        copied = SfmrReconstruction.load(copy_dir / "sfmr" / "undistorted.sfmr")
        assert Path(copied.workspace_dir).resolve() == copy_dir.resolve()

    def test_points_at_infinity_materialized(self, seoul_bull_workspace, tmp_path):
        """Undistortion materialises w=0 points to finite landmarks."""
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        positions_xyzw = recon.positions_xyzw.copy()
        assert len(positions_xyzw) > 0
        # Turn the first point into a point at infinity (w = 0).
        positions_xyzw[0] = [0.0, 0.0, 1.0, 0.0]
        recon = recon.clone_with_changes(positions=positions_xyzw)

        image_count, _output_dir, sfmr_out_path = undistort_reconstruction_images(
            recon=recon, output_dir=tmp_path / "undistorted"
        )

        assert image_count > 0
        assert sfmr_out_path is not None
        undist_recon = SfmrReconstruction.load(Path(sfmr_out_path))
        assert not np.asarray(undist_recon.point_is_at_infinity).any()

    def test_progress_reports_a_phase_and_a_count_per_image(self, undistorted_inside):
        """Each image is undistorted in a phase named by it, noting its sizes
        and kept features, and is counted once it is done."""
        image_names = undistorted_inside.recon.image_names
        n = len(image_names)
        assert [name for name, _ in undistorted_inside.image_phases] == image_names
        for name, note in undistorted_inside.image_phases:
            assert re.fullmatch(r"\d+x\d+ -> \d+x\d+ \(\d+/\d+ features\)", note), (
                name,
                note,
            )
        assert undistorted_inside.image_counts == tuple(
            (done, n) for done in range(1, n + 1)
        )

    def test_a_cancelled_progress_stops_before_the_first_image(
        self, undistorted_inside, tmp_path
    ):
        """A Progress cancelled before the call stops it with
        InterruptedError before any image is counted or written."""
        recon = SfmrReconstruction.load(undistorted_inside.source_sfmr)
        progress = Progress()
        progress.cancel()
        output_dir = tmp_path / "undistorted"

        with pytest.raises(InterruptedError):
            undistort_reconstruction_images(
                recon=recon, output_dir=output_dir, progress=progress
            )

        assert progress.collected().count() is None
        assert not (output_dir / recon.image_names[0]).exists()
        assert not (output_dir / "sfmr").exists()

    def test_image_dimensions_preserved(self, undistorted_inside):
        """Test that undistorted images maintain reasonable dimensions."""
        recon = undistorted_inside.recon
        undist_recon = undistorted_inside.undistorted_recon
        workspace_dir = Path(recon.workspace_dir)
        cam_idxs = np.asarray(undist_recon.camera_indexes)
        cameras = undist_recon.cameras

        for i, image_name in enumerate(undist_recon.image_names):
            cam = cameras[cam_idxs[i]]
            original_image = workspace_dir / image_name
            if original_image.exists():
                orig = read_image_rgb(original_image)
                orig_height, orig_width = orig.shape[:2]

                # Dimensions should match since we pass the source dimensions
                assert cam.width == orig_width
                assert cam.height == orig_height

    def test_actually_modifies_images(self, undistorted_inside, tmp_path):
        """Test that undistortion actually modifies pixel values for distorted cameras."""
        recon = undistorted_inside.recon

        # Check if any camera has distortion parameters
        cameras = recon.cameras
        has_distortion = any(cam.has_distortion for cam in cameras)

        if not has_distortion:
            pytest.skip("Test reconstruction has no lens distortion")

        output_dir_path = undistorted_inside.output_dir

        workspace_dir = Path(recon.workspace_dir)
        image_name = recon.image_names[0]

        orig_array = read_image_rgb(workspace_dir / image_name)
        undist_array = read_image_rgb(output_dir_path / image_name)

        assert orig_array.shape == undist_array.shape

        pixel_diff = np.mean(
            np.abs(orig_array.astype(float) - undist_array.astype(float))
        )
        # Writing the source image again without undistorting it changes its
        # pixels too, by the JPEG re-encoding alone; undistortion changes them
        # several times as much (about 10 against 1.4 on seoul_bull).
        reencoded_path = tmp_path / image_name
        reencoded_path.parent.mkdir(parents=True, exist_ok=True)
        write_image_rgb(reencoded_path, orig_array)
        reencode_diff = np.mean(
            np.abs(
                orig_array.astype(float) - read_image_rgb(reencoded_path).astype(float)
            )
        )
        assert pixel_diff > 3 * reencode_diff, (
            f"undistortion changed the pixels by {pixel_diff:.2f} on average, "
            f"not three times what re-encoding the source does ({reencode_diff:.2f})"
        )

    def test_inside_and_outside_produce_different_focals(
        self, undistorted_inside, undistorted_outside
    ):
        """Test that inside and outside fit modes produce different focal lengths."""
        recon = undistorted_inside.recon

        cameras = recon.cameras
        has_distortion = any(cam.has_distortion for cam in cameras)
        if not has_distortion:
            pytest.skip("Test reconstruction has no lens distortion")

        inside_sfmr_path = undistorted_inside.sfmr_out_path
        outside_sfmr_path = undistorted_outside.sfmr_out_path

        inside_recon = SfmrReconstruction.load(Path(inside_sfmr_path))
        outside_recon = SfmrReconstruction.load(Path(outside_sfmr_path))

        inside_cam = inside_recon.cameras[0].to_dict()
        outside_cam = outside_recon.cameras[0].to_dict()

        inside_fx = inside_cam["parameters"]["focal_length_x"]
        outside_fx = outside_cam["parameters"]["focal_length_x"]

        # They should differ for distorted cameras
        assert inside_fx != outside_fx


# =============================================================================
# New workspace / .sfmr / .sift tests
# =============================================================================


class TestUndistortWorkspace:
    def test_workspace_created(self, undistorted_inside):
        """Workspace config exists with correct feature_tool."""
        _, output_dir, _, _ = undistorted_inside.outputs()
        config_path = output_dir / ".sfm-workspace.json"
        assert config_path.exists()

        with open(config_path) as f:
            config = json.load(f)

        assert config["feature_tool"] == "sfmtool-undistort"
        assert config["version"] == 2
        assert "feature_prefix_dir" in config
        assert config["feature_type"] == "sift-sfmtool-undistort"
        # The source's conversion, at the top level of the options.
        assert config["feature_options"]["image_to_gray"] == {
            "formula": "0.2126*R + 0.7152*G + 0.0722*B"
        }
        # The workspace loads under the version 2 rules.
        assert load_workspace_config(output_dir) == config

    def test_the_output_keeps_the_source_s_qualities_or_the_default_ones(
        self, seoul_bull_workspace, tmp_path
    ):
        """The output workspace's file has `mipmap_options` after
        `feature_prefix_dir`, with the source's two qualities and its
        gamma and not the retired threshold the source's file holds, and the
        default options
        when the source's file has no `mipmap_options`. One image is
        undistorted each time."""
        from sfmtool.workspace import new_workspace_mipmap_options

        sfmr_path = seoul_bull_workspace
        config_path = sfmr_path.parent / ".sfm-workspace.json"
        config = json.loads(config_path.read_text())
        # Values unlike those of a new workspace, which the fixture has.
        config["mipmap_options"] = {
            "out_of_core_long_side": 2048,
            "jpeg_quality": 90,
            "full_resolution_jpeg_quality": 98,
            "gamma": 2.2,
        }
        config_path.write_text(json.dumps(config))
        _, output_dir, _, _ = _run_undistort(sfmr_path, tmp_path / "with", images=[0])
        out_config = json.loads((output_dir / ".sfm-workspace.json").read_text())
        assert list(out_config.items())[-2:] == [
            ("feature_prefix_dir", out_config["feature_prefix_dir"]),
            (
                "mipmap_options",
                {
                    "jpeg_quality": 90,
                    "full_resolution_jpeg_quality": 98,
                    "gamma": 2.2,
                },
            ),
        ]

        del config["mipmap_options"]
        config_path.write_text(json.dumps(config))
        _, output_dir, _, _ = _run_undistort(
            sfmr_path, tmp_path / "without", images=[0]
        )
        out_config = json.loads((output_dir / ".sfm-workspace.json").read_text())
        assert list(out_config.items())[-1] == (
            "mipmap_options",
            new_workspace_mipmap_options(),
        )

    def test_reads_the_features_the_reconstruction_was_built_from(
        self, seoul_bull_workspace, tmp_path
    ):
        """A workspace config changed after the solve does not redirect the read.

        The config is rewritten to name another feature tool and a features
        directory that holds no ``.sift`` files, as after a re-extraction. The
        command still reads the ``.sift`` files the reconstruction's metadata
        names, and records that feature tool as the source.
        """
        sfmr_path = seoul_bull_workspace
        config_path = sfmr_path.parent / ".sfm-workspace.json"
        config = json.loads(config_path.read_text())
        config["feature_tool"] = "opencv"
        config["feature_options"] = {"changed": True}
        config["feature_prefix_dir"] = "features/sift-opencv-does-not-exist"
        config_path.write_text(json.dumps(config))

        recon, output_dir, _, undistorted_recon = _run_undistort(sfmr_path, tmp_path)

        contents = recon.metadata()["workspace"]["contents"]
        assert contents["feature_tool"] != "opencv"
        out_config = json.loads((output_dir / ".sfm-workspace.json").read_text())
        assert (
            out_config["feature_options"]["source_feature_tool"]
            == contents["feature_tool"]
        )
        assert (
            out_config["feature_options"]["source_feature_options"]
            == contents["feature_options"]
        )
        assert undistorted_recon.image_count == recon.image_count

    def test_sfmr_output(self, undistorted_inside):
        """.sfmr exists, is loadable, has pinhole cameras and same image count."""
        recon, output_dir, sfmr_path, undistorted_recon = undistorted_inside.outputs()

        assert sfmr_path is not None
        sfmr_file = Path(sfmr_path)
        assert sfmr_file.exists()
        assert sfmr_file.name == "undistorted.sfmr"
        assert sfmr_file.parent.name == "sfmr"

        assert undistorted_recon is not None
        assert undistorted_recon.image_count == recon.image_count

        # All cameras should be PINHOLE
        for cam in undistorted_recon.cameras:
            assert cam.model == "PINHOLE"

    def test_sift_files_created(self, undistorted_inside):
        """One .sift file per image, readable."""
        recon, output_dir, _, undistorted_recon = undistorted_inside.outputs()

        with open(output_dir / ".sfm-workspace.json") as f:
            config = json.load(f)

        feature_prefix_dir = config["feature_prefix_dir"]

        for image_name in recon.image_names:
            image_basename = Path(image_name).name
            sift_path = (
                output_dir
                / Path(image_name).parent
                / feature_prefix_dir
                / (image_basename + ".sift")
            )
            assert sift_path.exists(), f"Missing .sift file: {sift_path}"

            with SiftFile(sift_path) as reader:
                positions = reader.read_positions()
                assert positions.dtype == np.float32
                assert positions.ndim == 2
                assert positions.shape[1] == 2

    def test_sift_files_are_version_2_with_readings_of_the_written_images(
        self, undistorted_inside
    ):
        """Each .sift is version 2, records the source's conversion, and holds
        the readings of the undistorted image file written beside it."""
        from sfmtool.fileio import read_image_rgb
        from sfmtool.sift import ImageToGray, image_readings_from_rgb

        recon, output_dir, _, _ = undistorted_inside.outputs()
        config = json.loads((output_dir / ".sfm-workspace.json").read_text())
        image_to_gray = config["feature_options"]["image_to_gray"]
        source = recon.metadata()["workspace"]["contents"]["feature_options"]
        assert image_to_gray == source["image_to_gray"]

        for image_name in recon.image_names[:3]:
            image_path = output_dir / image_name
            sift_path = (
                image_path.parent
                / config["feature_prefix_dir"]
                / (image_path.name + ".sift")
            )
            with SiftFile(sift_path) as reader:
                metadata = reader.metadata
                options = reader.feature_tool_metadata["feature_options"]
            assert metadata["version"] == 2
            assert options["image_to_gray"] == image_to_gray
            expected = image_readings_from_rgb(
                read_image_rgb(image_path), ImageToGray.from_json(image_to_gray)
            )
            assert metadata["sharpness"] == expected.sharpness
            assert metadata["gradient_structure_tensor_xx_yy_xy"] == list(
                expected.gradient_structure_tensor_xx_yy_xy
            )

    def test_feature_positions_in_bounds(self, undistorted_inside):
        """All feature positions are within pinhole image dimensions."""
        recon, output_dir, _, undistorted_recon = undistorted_inside.outputs()

        with open(output_dir / ".sfm-workspace.json") as f:
            config = json.load(f)

        feature_prefix_dir = config["feature_prefix_dir"]

        for i, image_name in enumerate(recon.image_names):
            cam = undistorted_recon.cameras[undistorted_recon.camera_indexes[i]]
            image_basename = Path(image_name).name
            sift_path = (
                output_dir
                / Path(image_name).parent
                / feature_prefix_dir
                / (image_basename + ".sift")
            )

            with SiftFile(sift_path) as reader:
                positions = reader.read_positions()

            if len(positions) > 0:
                assert np.all(positions[:, 0] >= 0)
                assert np.all(positions[:, 0] < cam.width)
                assert np.all(positions[:, 1] >= 0)
                assert np.all(positions[:, 1] < cam.height)

    def test_affine_shapes_transformed(self, undistorted_inside):
        """Affine shapes differ from source (transformation applied)."""
        from sfmtool._workspace import load_workspace_config
        from sfmtool.workspace import find_workspace_for_path

        sfmr_path = undistorted_inside.source_sfmr
        recon, output_dir, _, _ = undistorted_inside.outputs()

        source_workspace_dir = find_workspace_for_path(sfmr_path)
        source_config = load_workspace_config(source_workspace_dir)

        with open(output_dir / ".sfm-workspace.json") as f:
            undist_config = json.load(f)

        # Compare first image's affine shapes
        image_name = recon.image_names[0]
        image_path = Path(recon.workspace_dir) / image_name

        sift_path = get_sift_path_for_image(
            image_path,
            feature_tool=source_config["feature_tool"],
            feature_options=source_config["feature_options"],
        )
        with SiftFile(sift_path) as reader:
            src_shapes = reader.read_affine_shapes()

        image_basename = Path(image_name).name
        undist_sift_path = (
            output_dir
            / Path(image_name).parent
            / undist_config["feature_prefix_dir"]
            / (image_basename + ".sift")
        )
        with SiftFile(undist_sift_path) as reader:
            undist_shapes = reader.read_affine_shapes()

        # If distortion exists, shapes should differ
        cameras = recon.cameras
        has_distortion = any(cam.has_distortion for cam in cameras)
        if has_distortion and len(src_shapes) > 0 and len(undist_shapes) > 0:
            # Shapes won't be directly comparable element-wise (some may be dropped),
            # but at least the first few should differ
            min_len = min(len(src_shapes), len(undist_shapes))
            if min_len > 0:
                assert not np.allclose(
                    src_shapes[:min_len], undist_shapes[:min_len], atol=1e-6
                )

    def test_feature_count_leq_original(self, undistorted_inside):
        """Undistorted features <= original feature count per image."""
        from sfmtool._workspace import load_workspace_config
        from sfmtool.workspace import find_workspace_for_path

        sfmr_path = undistorted_inside.source_sfmr
        recon, output_dir, _, _ = undistorted_inside.outputs()

        source_workspace_dir = find_workspace_for_path(sfmr_path)
        source_config = load_workspace_config(source_workspace_dir)

        with open(output_dir / ".sfm-workspace.json") as f:
            undist_config = json.load(f)

        for image_name in recon.image_names:
            image_path = Path(recon.workspace_dir) / image_name

            sift_path = get_sift_path_for_image(
                image_path,
                feature_tool=source_config["feature_tool"],
                feature_options=source_config["feature_options"],
            )
            with SiftFile(sift_path) as reader:
                src_count = reader.metadata["feature_count"]

            image_basename = Path(image_name).name
            undist_sift_path = (
                output_dir
                / Path(image_name).parent
                / undist_config["feature_prefix_dir"]
                / (image_basename + ".sift")
            )
            with SiftFile(undist_sift_path) as reader:
                undist_count = reader.metadata["feature_count"]

            assert undist_count <= src_count

    def test_descriptors_unchanged(self, undistorted_inside):
        """Surviving descriptors match source descriptors."""
        from sfmtool._workspace import load_workspace_config
        from sfmtool.workspace import find_workspace_for_path

        sfmr_path = undistorted_inside.source_sfmr
        recon, output_dir, _, _ = undistorted_inside.outputs()

        source_workspace_dir = find_workspace_for_path(sfmr_path)
        source_config = load_workspace_config(source_workspace_dir)

        with open(output_dir / ".sfm-workspace.json") as f:
            undist_config = json.load(f)

        # Check first image
        image_name = recon.image_names[0]
        image_path = Path(recon.workspace_dir) / image_name

        sift_path = get_sift_path_for_image(
            image_path,
            feature_tool=source_config["feature_tool"],
            feature_options=source_config["feature_options"],
        )
        with SiftFile(sift_path) as reader:
            src_descriptors = reader.read_descriptors()

        image_basename = Path(image_name).name
        undist_sift_path = (
            output_dir
            / Path(image_name).parent
            / undist_config["feature_prefix_dir"]
            / (image_basename + ".sift")
        )
        with SiftFile(undist_sift_path) as reader:
            undist_descriptors = reader.read_descriptors()

        # Undistorted descriptors should be a subset of source
        # Since features are filtered but order is preserved, each undistorted
        # descriptor should match the corresponding source descriptor
        assert len(undist_descriptors) <= len(src_descriptors)
        if len(undist_descriptors) > 0:
            # The first undistorted descriptor should match some source descriptor
            # (it's the first kept feature from the source)
            found = False
            for src_desc in src_descriptors:
                if np.array_equal(undist_descriptors[0], src_desc):
                    found = True
                    break
            assert found, "First undistorted descriptor not found in source"

    def test_tracks_valid(self, undistorted_inside):
        """Track feature indexes are valid, observation counts sum matches."""
        recon, output_dir, _, undistorted_recon = undistorted_inside.outputs()

        track_img_idxs = np.asarray(undistorted_recon.track_image_indexes)
        track_pt3d_idxs = np.asarray(undistorted_recon.track_point_indexes)
        obs_counts = np.asarray(undistorted_recon.observation_counts)

        # All image indexes valid
        assert np.all(track_img_idxs < undistorted_recon.image_count)

        # All point indexes valid
        assert np.all(track_pt3d_idxs < undistorted_recon.point_count)

        # observation_counts sum == total observations
        assert int(obs_counts.sum()) == len(track_img_idxs)

        # Each observation count matches actual count per point
        computed_counts = np.bincount(
            track_pt3d_idxs, minlength=undistorted_recon.point_count
        )
        np.testing.assert_array_equal(obs_counts, computed_counts)

    def test_no_orphan_points(self, undistorted_inside):
        """Every 3D point has at least one observation."""
        _, _, _, undistorted_recon = undistorted_inside.outputs()

        obs_counts = np.asarray(undistorted_recon.observation_counts)
        assert np.all(obs_counts > 0), "Found 3D points with zero observations"

    def test_poses_preserved(self, undistorted_inside):
        """Quaternions and translations are unchanged by undistortion."""
        recon, _, _, undistorted_recon = undistorted_inside.outputs()

        np.testing.assert_array_almost_equal(
            np.asarray(recon.quaternions_wxyz),
            np.asarray(undistorted_recon.quaternions_wxyz),
            decimal=10,
        )
        np.testing.assert_array_almost_equal(
            np.asarray(recon.translations),
            np.asarray(undistorted_recon.translations),
            decimal=10,
        )

    def test_3d_points_subset(self, undistorted_inside):
        """Output 3D points are a subset of input 3D points."""
        recon, _, _, undistorted_recon = undistorted_inside.outputs()

        assert undistorted_recon.point_count <= recon.point_count

        # Each output point position should exist in the input
        src_positions = np.asarray(recon.positions)
        dst_positions = np.asarray(undistorted_recon.positions)

        for pos in dst_positions:
            dists = np.linalg.norm(src_positions - pos, axis=1)
            assert np.min(dists) < 1e-10, f"Output point {pos} not found in input"

    def test_thumbnail_128x128(self, undistorted_inside):
        """Thumbnails in .sift files are 128x128x3."""
        recon, output_dir, _, _ = undistorted_inside.outputs()

        with open(output_dir / ".sfm-workspace.json") as f:
            config = json.load(f)

        feature_prefix_dir = config["feature_prefix_dir"]
        image_name = recon.image_names[0]
        image_basename = Path(image_name).name
        sift_path = (
            output_dir
            / Path(image_name).parent
            / feature_prefix_dir
            / (image_basename + ".sift")
        )

        with SiftFile(sift_path) as reader:
            thumbnail = reader.read_thumbnail()

        assert thumbnail.shape == (128, 128, 3)
        assert thumbnail.dtype == np.uint8

    def test_camera_indexes_valid(self, undistorted_inside):
        """All camera_indexes reference valid cameras."""
        _, _, _, undistorted_recon = undistorted_inside.outputs()

        cam_indexes = np.asarray(undistorted_recon.camera_indexes)
        num_cameras = undistorted_recon.camera_count
        assert np.all(cam_indexes < num_cameras)


# =============================================================================
# Rig data
# =============================================================================


class TestUndistortRig:
    def test_sensor_camera_with_no_images_gets_a_pinhole(
        self, seoul_bull_workspace, tmp_path
    ):
        """A rig sensor whose camera no image uses keeps a pinhole camera.

        A subset of a rig reconstruction keeps every sensor, so a sensor whose
        images were all dropped names a camera with no image.
        """
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        n = recon.image_count
        cam0 = recon.cameras[0]
        # A second camera, a copy of the first at half the focal length, that
        # only rig sensor 1 names.
        d = cam0.to_dict()
        params = dict(d["parameters"])
        for key in ("focal_length", "focal_length_x", "focal_length_y"):
            if key in params:
                params[key] = params[key] / 2
        cam1 = type(cam0).from_dict({**d, "parameters": params})
        rig_frame_data = {
            "rigs_metadata": {
                "rig_count": 1,
                "sensor_count": 2,
                "rigs": [
                    {
                        "name": "rig0",
                        "sensor_count": 2,
                        "sensor_offset": 0,
                        "ref_sensor_name": "sensor0",
                        "sensor_names": ["sensor0", "sensor1"],
                    }
                ],
            },
            "sensor_camera_indexes": np.array([0, 1], dtype=np.uint32),
            "sensor_quaternions_wxyz": np.array(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
            ),
            "sensor_translations_xyz": np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            "frames_metadata": {"frame_count": n},
            "rig_indexes": np.zeros(n, dtype=np.uint32),
            "image_sensor_indexes": np.zeros(n, dtype=np.uint32),
            "image_frame_indexes": np.arange(n, dtype=np.uint32),
        }
        data = read_sfmr(seoul_bull_workspace)
        data["cameras"] = [cam0, cam1]
        data["metadata"]["camera_count"] = 2
        data["per_image_adjustments"] = [[], []]
        data["rolling_shutter_scanlines"] = [None, None]
        data["rig_frame_data"] = rig_frame_data
        rig_path = seoul_bull_workspace.parent / "rig.sfmr"
        write_sfmr(rig_path, data)

        _, _, _, undistorted = _run_undistort(rig_path, tmp_path)

        assert len(undistorted.cameras) == 2
        assert all(cam.model == "PINHOLE" for cam in undistorted.cameras)
        out_sensor_cameras = np.asarray(
            undistorted.rig_frame_data["sensor_camera_indexes"]
        )
        assert out_sensor_cameras.tolist() == [0, 1]
        assert set(np.asarray(undistorted.camera_indexes).tolist()) == {0}
        # The image-less camera's pinhole is fitted at the camera's own size.
        pinhole = undistorted.cameras[1]
        expected = cam1.best_fit_inside_pinhole(cam1.width, cam1.height)
        assert (pinhole.width, pinhole.height) == (cam1.width, cam1.height)
        assert pinhole.to_dict()["parameters"] == pytest.approx(
            expected.to_dict()["parameters"]
        )


# =============================================================================
# E2E CLI test
# =============================================================================


class TestUndistortE2E:
    def test_undistort_command(self, seoul_bull_workspace, tmp_path):
        """Run the undistort command on a real reconstruction."""
        sfmr_path = seoul_bull_workspace

        runner = CliRunner()
        result = runner.invoke(main, ["undistort", str(sfmr_path)])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert "Undistorted 17 images" in result.output
        # A line for the first three images and then every tenth, from the
        # command's progress handler.
        image_lines = re.findall(
            r"^  \[(\d+)/17\] \S+: \d+x\d+ -> ", result.output, re.M
        )
        assert image_lines == ["1", "2", "3", "10"]
        # The output paths are printed once, in the closing summary.
        assert result.output.count("Output directory: ") == 1
        assert result.output.count("Reconstruction: ") == 1
        assert "Successfully undistorted" not in result.output

        # Clean up the output directory created next to the fixture sfmr
        import shutil

        output_dir = sfmr_path.parent / f"{sfmr_path.stem}_undistorted"
        if output_dir.exists():
            shutil.rmtree(output_dir)

    def test_undistort_command_fit_outside(self, seoul_bull_workspace, tmp_path):
        """Run the undistort command with --fit outside."""
        sfmr_path = seoul_bull_workspace

        runner = CliRunner()
        result = runner.invoke(main, ["undistort", str(sfmr_path), "--fit", "outside"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert "Undistorted 17 images" in result.output

        # Clean up
        import shutil

        output_dir = sfmr_path.parent / f"{sfmr_path.stem}_undistorted"
        if output_dir.exists():
            shutil.rmtree(output_dir)


# =============================================================================
# PNG sources: alpha is kept, a 16-bit source is written at 8 bits
# =============================================================================
#
# Each test undistorts only image 0, the PNG, and image 1, a JPEG: the other 15
# images take the JPEG path image 1 already takes, and no assertion reads them.


def _as_png(sfmr_path: Path, index: int, pixels_bgr: np.ndarray) -> Path:
    """A copy of the reconstruction in the same workspace whose image `index` is
    a PNG holding `pixels_bgr` (written by OpenCV, so in BGR or BGRA order),
    with that image's `.sift` copied under the new name."""
    data = read_sfmr(sfmr_path)
    recon = SfmrReconstruction.load(sfmr_path)
    workspace = Path(recon.workspace_dir)
    old_name = data["image_names"][index]
    new_name = str(Path(old_name).with_suffix(".png").as_posix())
    old_path = workspace / old_name
    assert cv2.imwrite(str(workspace / new_name), pixels_bgr)
    for sift in old_path.parent.rglob(Path(old_name).name + ".sift"):
        shutil.copy(sift, sift.with_name(Path(new_name).name + ".sift"))
    data["image_names"] = list(data["image_names"])
    data["image_names"][index] = new_name
    out = sfmr_path.with_name("png_source.sfmr")
    write_sfmr(out, data)
    return out


def _source_shape(sfmr_path: Path, index: int) -> tuple[int, int]:
    recon = SfmrReconstruction.load(sfmr_path)
    rgb = read_image_rgb(Path(recon.workspace_dir) / recon.image_names[index])
    return rgb.shape[:2]


def test_undistorting_an_rgba_png_keeps_its_alpha(seoul_bull_workspace, tmp_path):
    h, w = _source_shape(seoul_bull_workspace, 0)
    # One colour whose channels all differ, so a red/blue swap on the way
    # through the reader, the remap, the write or the thumbnail shows.
    rgb = (200, 50, 10)
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[..., :3] = rgb[::-1]  # cv2.imwrite takes BGRA
    bgra[..., 3] = 255
    bgra[: h // 2, :, 3] = 0  # the top half carries no data
    sfmr = _as_png(seoul_bull_workspace, 0, bgra)

    recon, output_dir, _, undistorted = _run_undistort(sfmr, tmp_path, images=[0, 1])

    out = output_dir / recon.image_names[0]
    assert out.suffix == ".png"
    assert image_has_alpha(out)
    rgba = read_image_rgba(out)
    assert (rgba[: h // 4, w // 4 : 3 * w // 4, 3] == 0).all()
    assert (rgba[3 * h // 4 :, w // 4 : 3 * w // 4, 3] == 255).all()
    oh, ow = rgba.shape[:2]
    np.testing.assert_array_equal(rgba[oh // 2, ow // 2, :3], rgb)
    thumbnail = np.asarray(undistorted.thumbnails_y_x_rgb)[0]
    np.testing.assert_array_equal(thumbnail[64, 64], rgb)
    # The JPEG sources stay without alpha.
    assert not image_has_alpha(output_dir / recon.image_names[1])


def test_undistorting_an_rgb_png_keeps_its_colour(seoul_bull_workspace, tmp_path):
    h, w = _source_shape(seoul_bull_workspace, 0)
    rgb = (200, 50, 10)
    bgr = np.empty((h, w, 3), dtype=np.uint8)
    bgr[...] = rgb[::-1]  # cv2.imwrite takes BGR
    sfmr = _as_png(seoul_bull_workspace, 0, bgr)

    recon, output_dir, _, _ = _run_undistort(sfmr, tmp_path, images=[0, 1])

    out = output_dir / recon.image_names[0]
    assert not image_has_alpha(out)
    written = read_image_rgb(out)
    oh, ow = written.shape[:2]
    np.testing.assert_array_equal(written[oh // 2, ow // 2], rgb)
    # The JPEG sources are written as JPEGs, in RGB order too.
    jpeg = read_image_rgb(output_dir / recon.image_names[1])
    source = read_image_rgb(Path(recon.workspace_dir) / recon.image_names[1])
    assert jpeg.shape == source.shape
    assert np.abs(jpeg.astype(int).mean((0, 1)) - source.mean((0, 1))).max() < 3


def test_undistorting_a_16_bit_png_writes_8_bits(seoul_bull_workspace, tmp_path):
    h, w = _source_shape(seoul_bull_workspace, 0)
    bgr16 = np.full((h, w, 3), 40000, dtype=np.uint16)
    sfmr = _as_png(seoul_bull_workspace, 0, bgr16)

    recon, output_dir, _, _ = _run_undistort(sfmr, tmp_path, images=[0, 1])

    written = cv2.imread(str(output_dir / recon.image_names[0]), cv2.IMREAD_UNCHANGED)
    assert written.dtype == np.uint8
    assert written.shape[2] == 3
    # 40000 / 65535 of full scale is 156 at 8 bits.
    middle = written[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    assert (np.abs(middle.astype(int) - 156) <= 1).all()


def test_the_aniso_filter_averages_through_the_source_workspace_s_gamma(
    seoul_bull_workspace, tmp_path
):
    """Each photograph's pyramid is averaged through the `gamma` of the source
    workspace's `mipmap_options`, sRGB when the object has none. Image 0 is a
    fine checkerboard, and its camera a barrel lens whose outside fit shrinks
    the photograph, so the filter reads reduced levels: through sRGB they are
    brighter than the mean of the stored values, which gamma 1 keeps."""
    h, w = _source_shape(seoul_bull_workspace, 0)
    rows, cols = np.indices((h, w))
    checker = np.where((rows + cols) % 2 == 0, 0, 255).astype(np.uint8)
    checker = np.repeat(checker[..., None], 3, axis=2)
    sfmr = _as_png(seoul_bull_workspace, 0, checker)
    data = read_sfmr(sfmr)
    camera = type(data["cameras"][0]).from_dict(
        {
            "model": "SIMPLE_RADIAL",
            "width": w,
            "height": h,
            "parameters": {
                "focal_length": 350.0,
                "principal_point_x": w / 2,
                "principal_point_y": h / 2,
                "radial_distortion_k1": -0.2,
            },
        }
    )
    data["cameras"] = [camera]
    write_sfmr(sfmr, data)
    warp = WarpMap.from_cameras(src=camera, dst=camera.best_fit_outside_pinhole(w, h))

    config_path = seoul_bull_workspace.parent / ".sfm-workspace.json"
    config = json.loads(config_path.read_text())
    means = {}
    for name, gamma in [("absent", None), ("srgb", "sRGB"), ("one", 1)]:
        options = {"jpeg_quality": 95, "full_resolution_jpeg_quality": 95}
        if gamma is not None:
            options["gamma"] = gamma
        config["mipmap_options"] = options
        config_path.write_text(json.dumps(config))
        recon, output_dir, _, _ = _run_undistort(
            sfmr, tmp_path / name, fit="outside", images=[0]
        )
        written = read_image_rgb(output_dir / recon.image_names[0])
        np.testing.assert_array_equal(
            written, warp.remap_aniso(checker, gamma=gamma or "sRGB")
        )
        means[name] = written[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean()
    assert means["absent"] == means["srgb"]
    assert abs(means["one"] - 127.5) < 1
    assert means["srgb"] - means["one"] > 3
