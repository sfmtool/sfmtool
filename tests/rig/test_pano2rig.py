# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for pano2rig and insv2rig modules."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.rig.pano2rig import (
    _cubemap_rotations,
    convert_panoramas,
    default_face_size,
    extract_perspective_face,
    find_panorama_images,
    write_pano_camrig,
)
from sfmtool.cli import main
from sfmtool.fileio import read_image_rgb, write_image_rgb
from sfmtool.rig import insv2rig

from ..conftest import file_bytes, link_directory


# =============================================================================
# Helpers
# =============================================================================


def _make_test_equirect(width=400, height=200):
    """Create a synthetic equirectangular image with a gradient pattern."""
    u = np.linspace(0, 255, width, dtype=np.uint8)
    v = np.linspace(0, 255, height, dtype=np.uint8)
    h_grad = np.tile(u, (height, 1))
    v_grad = np.tile(v[:, np.newaxis], (1, width))
    return np.stack([h_grad, v_grad, np.full_like(h_grad, 128)], axis=-1)


# =============================================================================
# Rotation tests
# =============================================================================


class TestRotations:
    def test_cubemap_has_6_faces(self):
        rotations = _cubemap_rotations()
        assert len(rotations) == 6

    def test_cubemap_front_is_identity(self):
        rotations = _cubemap_rotations()
        R = rotations[0].to_rotation_matrix()
        np.testing.assert_allclose(R, np.eye(3), atol=1e-15)

    def test_cubemap_rotations_are_orthogonal(self):
        for q in _cubemap_rotations():
            R = q.to_rotation_matrix()
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-14)
            np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-14)

    def test_cubemap_axes_are_orthogonal_pairs(self):
        """Front/back, left/right, top/bottom should have opposite optical axes."""
        rotations = _cubemap_rotations()
        axes = [q.to_rotation_matrix().T @ np.array([0, 0, 1.0]) for q in rotations]
        # front (+Z) and back (-Z)
        np.testing.assert_allclose(axes[0] + axes[2], 0, atol=1e-14)
        # right (+X) and left (-X)
        np.testing.assert_allclose(axes[1] + axes[3], 0, atol=1e-14)
        # top (+Y) and bottom (-Y)
        np.testing.assert_allclose(axes[4] + axes[5], 0, atol=1e-14)


# =============================================================================
# Face extraction tests
# =============================================================================


class TestFaceExtraction:
    def test_face_shape(self):
        equirect = _make_test_equirect(400, 200)
        rotations = _cubemap_rotations()
        face = extract_perspective_face(equirect, rotations[0], 100)
        assert face.shape == (100, 100, 3)

    def test_face_not_all_black(self):
        equirect = _make_test_equirect(400, 200)
        rotations = _cubemap_rotations()
        for R in rotations:
            face = extract_perspective_face(equirect, R, 100)
            assert face.mean() > 0, "Face should not be all black"

    def test_front_face_center_matches_equirect_center(self):
        width, height = 400, 200
        equirect = np.zeros((height, width, 3), dtype=np.uint8)
        cx, cy = width // 2, height // 2
        equirect[cy - 5 : cy + 5, cx - 5 : cx + 5] = 255

        rotations = _cubemap_rotations()
        face_size = 100
        face = extract_perspective_face(equirect, rotations[0], face_size)

        fc = face_size // 2
        center_brightness = face[fc, fc].mean()
        assert center_brightness > 200, (
            f"Center should be bright, got {center_brightness}"
        )

    def test_grayscale_input(self):
        equirect = np.random.randint(0, 256, (200, 400), dtype=np.uint8)
        rotations = _cubemap_rotations()
        face = extract_perspective_face(equirect, rotations[0], 50)
        assert face.shape == (50, 50), "Grayscale face should be 2D"

    def test_different_face_sizes(self):
        equirect = _make_test_equirect(800, 400)
        R = _cubemap_rotations()[0]
        for size in [32, 64, 128, 256]:
            face = extract_perspective_face(equirect, R, size)
            assert face.shape[:2] == (size, size)


# =============================================================================
# Default face size tests
# =============================================================================


class TestDefaultFaceSize:
    def test_standard_panorama(self):
        assert default_face_size(4000) == 1000

    def test_small_panorama(self):
        assert default_face_size(800) == 200


# =============================================================================
# Find panorama images tests
# =============================================================================


class TestFindPanoramaImages:
    def test_finds_images(self, tmp_path):
        (tmp_path / "pano_01.jpg").write_bytes(b"fake")
        (tmp_path / "pano_02.png").write_bytes(b"fake")
        (tmp_path / "readme.txt").write_text("not an image")
        images = find_panorama_images(tmp_path).paths
        assert len(images) == 2
        assert images[0].name == "pano_01.jpg"
        assert images[1].name == "pano_02.png"

    def test_numbers_past_their_padding_keep_their_sequence(self, tmp_path):
        """Panoramas are in the image name order, so `pano_10000.jpg` comes
        after `pano_9999.jpg` and gets the later frame number; plain name
        order would put it before `pano_1018.jpg`."""
        names = ["pano_10000.jpg", "pano_1018.jpg", "pano_9999.jpg", "cover.jpg"]
        for name in names:
            (tmp_path / name).write_bytes(b"fake")
        images = find_panorama_images(tmp_path).paths
        assert [p.name for p in images] == [
            "cover.jpg",
            "pano_1018.jpg",
            "pano_9999.jpg",
            "pano_10000.jpg",
        ]

    def test_empty_dir(self, tmp_path):
        images = find_panorama_images(tmp_path).paths
        assert len(images) == 0


# =============================================================================
# Integration: convert_panoramas
# =============================================================================


class TestConvertPanoramas:
    def _create_test_panoramas(self, tmp_path, count=2, width=400, height=200):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        for i in range(count):
            img = _make_test_equirect(width, height)
            write_image_rgb(input_dir / f"pano_{i:03d}.jpg", img)
        return input_dir

    def test_cubemap_conversion(self, tmp_path):
        input_dir = self._create_test_panoramas(tmp_path)
        output_dir = tmp_path / "output"

        num_panos, face_size, face_names = convert_panoramas(input_dir, output_dir)

        assert num_panos == 2
        assert face_size == 100  # 400 / 4
        assert len(face_names) == 6

        for name in face_names:
            face_dir = output_dir / name
            assert face_dir.is_dir()
            images = list(face_dir.glob("*.jpg"))
            assert len(images) == 2

    def test_custom_face_size(self, tmp_path):
        input_dir = self._create_test_panoramas(tmp_path)
        output_dir = tmp_path / "output"

        _, face_size, _ = convert_panoramas(input_dir, output_dir, face_size=64)
        assert face_size == 64

        face_img = read_image_rgb(output_dir / "front" / "frame_000000.jpg")
        assert face_img.shape[:2] == (64, 64)

    def test_face_keeps_the_panorama_colour(self, tmp_path):
        # One colour whose channels all differ, so a red/blue swap between the
        # read and the write shows in the face.
        rgb = (200, 50, 10)
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pano = np.empty((200, 400, 3), dtype=np.uint8)
        pano[...] = rgb
        write_image_rgb(input_dir / "pano_000.jpg", pano)
        output_dir = tmp_path / "output"

        convert_panoramas(input_dir, output_dir, face_size=32)

        face = read_image_rgb(output_dir / "front" / "frame_000000.jpg")
        centre = face[16, 16].astype(int)
        assert (np.abs(centre - rgb) <= 6).all(), centre

    def test_empty_input_raises(self, tmp_path):
        input_dir = tmp_path / "empty"
        input_dir.mkdir()
        output_dir = tmp_path / "output"

        with pytest.raises(ValueError, match="No panorama images found"):
            convert_panoramas(input_dir, output_dir)


# =============================================================================
# Write cubemap .camrig tests
# =============================================================================


class TestPano2rigCamrig:
    """`write_pano_camrig` builds the six-face cubemap `.camrig`."""

    _FACE_NAMES = ["front", "right", "back", "left", "top", "bottom"]

    def test_writes_a_valid_cubemap_rig(self, tmp_path):
        from sfmtool.fileio import read_camrig, verify_camrig

        camrig_path = tmp_path / "cubemap.camrig"
        write_pano_camrig(
            camrig_path,
            rig_name="cubemap",
            face_names=self._FACE_NAMES,
            rotations=_cubemap_rotations(),
            face_size=512,
        )
        assert camrig_path.exists()
        valid, errors = verify_camrig(str(camrig_path))
        assert valid, errors

        data = read_camrig(str(camrig_path))
        meta = data["metadata"]
        assert meta["rig_type"] == "cubemap"
        assert meta["sensor_count"] == 6
        assert meta["camera_count"] == 1
        assert meta["rig_attributes"] == {}
        assert data["sensor_image_patterns"] == [
            f"{name}/frame_%06d.jpg" for name in self._FACE_NAMES
        ]

    def test_camera_is_a_square_90deg_pinhole(self, tmp_path):
        from sfmtool.fileio import read_camrig

        camrig_path = tmp_path / "cubemap.camrig"
        write_pano_camrig(
            camrig_path,
            rig_name="cubemap",
            face_names=self._FACE_NAMES,
            rotations=_cubemap_rotations(),
            face_size=512,
        )
        cam = read_camrig(str(camrig_path))["cameras"][0]
        assert cam["model"] == "PINHOLE"
        assert cam["width"] == 512 and cam["height"] == 512
        # 90° FOV over a 512-px square: fx = fy = 256, principal point at centre.
        assert cam["parameters"]["focal_length_x"] == 256.0
        assert cam["parameters"]["focal_length_y"] == 256.0
        assert cam["parameters"]["principal_point_x"] == 256.0
        assert cam["parameters"]["principal_point_y"] == 256.0

    def test_cocentric_zero_translations(self, tmp_path):
        from sfmtool.fileio import read_camrig

        camrig_path = tmp_path / "cubemap.camrig"
        write_pano_camrig(
            camrig_path,
            rig_name="cubemap",
            face_names=self._FACE_NAMES,
            rotations=_cubemap_rotations(),
            face_size=256,
        )
        data = read_camrig(str(camrig_path))
        np.testing.assert_array_equal(data["translations_xyz"], 0)
        # Front (sensor 0) sits at the identity sensor_from_rig pose.
        np.testing.assert_allclose(
            data["quaternions_wxyz"][0], [1, 0, 0, 0], atol=1e-14
        )


# =============================================================================
# CLI tests
# =============================================================================


class TestPano2rigCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["pano2rig", "--help"])
        assert result.exit_code == 0
        assert "equirectangular" in result.output.lower()

    def test_basic_invocation(self, tmp_path):
        from sfmtool._workspace import init_workspace

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        img = _make_test_equirect(400, 200)
        write_image_rgb(input_dir / "test_pano.jpg", img)

        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()
        init_workspace(workspace_dir)

        output_dir = workspace_dir / "images"

        runner = CliRunner()
        result = runner.invoke(
            main, ["pano2rig", str(input_dir), "-o", str(output_dir)]
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert (workspace_dir / ".sfm-workspace.json").exists()
        assert (output_dir / "cubemap.camrig").exists()
        assert (output_dir / "front").is_dir()
        assert (output_dir / "front" / "frame_000000.jpg").exists()


def _new_workspace(path: Path) -> Path:
    from sfmtool._workspace import init_workspace

    path.mkdir()
    init_workspace(path)
    return path


class TestPano2rigKeepsFiles:
    """`sfm pano2rig` replaces no file: a face directory that is not empty, or a
    `cubemap.camrig`, is refused before anything is written."""

    @staticmethod
    def _run(input_dir, output_dir):
        args = ["pano2rig", str(input_dir), "-o", str(output_dir), "--face-size", "16"]
        return CliRunner().invoke(main, args)

    @staticmethod
    def _panoramas(directory, names):
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            write_image_rgb(directory / name, _make_test_equirect(64, 32))

    @pytest.mark.parametrize("spelling", ["direct", "link", "letter case", ".."])
    def test_panoramas_in_a_face_directory_are_kept(self, tmp_path, spelling):
        workspace = _new_workspace(tmp_path / "ws")
        self._panoramas(workspace / "front", [f"frame_00000{i}.jpg" for i in range(3)])
        output_dir = workspace
        if spelling == "link":
            output_dir = tmp_path / "link"
            link_directory(workspace, output_dir)
        elif spelling == "letter case":
            output_dir = tmp_path / "WS"
            if not output_dir.exists():
                pytest.skip("the file system tells letter case apart")
        elif spelling == "..":
            output_dir = workspace / "front" / ".."
        before = file_bytes(workspace)

        result = self._run(workspace / "front", output_dir)

        assert file_bytes(workspace) == before
        assert result.exit_code == 1
        assert (
            "already holds front/ (with frame_000000.jpg and 2 more). "
            "Nothing was written." in result.output
        )

    @pytest.mark.parametrize(
        "held, listed",
        [
            ("cubemap.camrig", "cubemap.camrig"),
            ("bottom/frame_000000.jpg", "bottom/ (with frame_000000.jpg)"),
            ("left", "left (not a directory)"),
        ],
    )
    def test_any_file_in_the_way_is_kept(self, tmp_path, held, listed):
        self._panoramas(tmp_path / "in", ["p.jpg"])
        workspace = _new_workspace(tmp_path / "ws")
        (workspace / held).parent.mkdir(exist_ok=True)
        (workspace / held).write_bytes(b"another capture")
        before = file_bytes(workspace)

        result = self._run(tmp_path / "in", workspace)

        assert file_bytes(workspace) == before
        assert result.exit_code == 1
        assert f"already holds {listed}. Nothing was written." in result.output

    def test_a_failed_run_is_refused_until_what_it_left_is_deleted(self, tmp_path):
        """The output may hold other files and an empty face directory. The
        refusal after a failure lists every directory to delete."""
        self._panoramas(tmp_path / "in", ["p1.jpg", "p2.jpg"])
        unreadable = tmp_path / "in" / "p2.jpg"
        readable = unreadable.read_bytes()
        unreadable.write_bytes(b"not an image")
        workspace = _new_workspace(tmp_path / "ws")
        (workspace / "photo.jpg").write_bytes(b"a photograph")
        (workspace / "front").mkdir()
        before = file_bytes(workspace)

        assert "Failed to read panorama image" in (
            self._run(tmp_path / "in", workspace).output
        )
        unreadable.write_bytes(readable)
        result = self._run(tmp_path / "in", workspace)
        assert result.exit_code == 1
        faces = ["front", "right", "back", "left", "top", "bottom"]
        listed = ", ".join(f"{f}/ (with frame_000000.jpg)" for f in faces)
        assert f"already holds {listed}. Nothing was written." in result.output

        for face in faces:
            shutil.rmtree(workspace / face)
        result = self._run(tmp_path / "in", workspace)
        assert result.exit_code == 0, result.output
        after = file_bytes(workspace)
        assert after.keys() - before.keys() == {
            "cubemap.camrig",
            *(f"{f}/frame_00000{i}.jpg" for f in faces for i in range(2)),
        }
        assert {name: after[name] for name in before} == before


@pytest.fixture(scope="module")
def insv_videos(tmp_path_factory) -> dict[str, Path]:
    """Two frames in each stream layout, and one whose frames are not 2:1."""
    folder = tmp_path_factory.mktemp("insv")
    layouts = {"side by side": ["64x32"], "dual": ["32x32", "32x32"]}
    layouts["single lens"] = ["32x32"]
    paths = {}
    for layout, sizes in layouts.items():
        path = folder / layout.replace(" ", "_") / "clip.insv"
        path.parent.mkdir()
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        for size in sizes:
            args += ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate=2:duration=1"]
        for i in range(len(sizes)):
            args += ["-map", f"{i}:v"]
        args += ["-c:v", "mpeg4", "-f", "mp4", str(path)]
        subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
        paths[layout] = path
    return paths


class TestInsv2rigKeepsFiles:
    """`sfm insv2rig` replaces and deletes no file it did not write."""

    @staticmethod
    def _run(video, output_dir):
        return CliRunner().invoke(main, ["insv2rig", str(video), "-o", str(output_dir)])

    _WRITTEN = {
        "clip.camrig",
        *(f"fisheye_{s}/frame_00000{i}.jpg" for s in ("left", "right") for i in (1, 2)),
    }

    @pytest.mark.parametrize("layout", ["side by side", "dual"])
    @pytest.mark.parametrize(
        "held, listed",
        [
            ("fisheye_left/frame_000001.jpg", "fisheye_left/ (with frame_000001.jpg)"),
            ("fisheye_right/other.txt", "fisheye_right/ (with other.txt)"),
            ("clip.camrig", "clip.camrig"),
        ],
    )
    def test_any_file_in_the_way_is_kept(
        self, insv_videos, tmp_path, layout, held, listed
    ):
        workspace = _new_workspace(tmp_path / "ws")
        (workspace / held).parent.mkdir(exist_ok=True)
        (workspace / held).write_bytes(b"another video")
        before = file_bytes(workspace)

        result = self._run(insv_videos[layout], workspace)

        assert file_bytes(workspace) == before
        assert result.exit_code == 1
        assert f"already holds {listed}. Nothing was written." in result.output

    @pytest.mark.parametrize("layout", ["side by side", "dual"])
    def test_other_files_in_the_output_are_kept_and_not_read(
        self, insv_videos, tmp_path, layout
    ):
        """A `_temp_frames` directory, whose frame is not taken for one of the
        video, stays, and the run leaves nothing but its output."""
        workspace = _new_workspace(tmp_path / "ws")
        (workspace / "_temp_frames").mkdir()
        write_image_rgb(
            workspace / "_temp_frames" / "frame_000009.jpg",
            np.zeros((32, 64, 3), dtype=np.uint8),
        )
        before = file_bytes(workspace)

        result = self._run(insv_videos[layout], workspace)

        assert result.exit_code == 0, result.output
        after = file_bytes(workspace)
        assert after.keys() - before.keys() == self._WRITTEN
        assert {name: after.get(name) for name in before} == before

    @pytest.mark.parametrize("layout", ["side by side", "dual"])
    def test_a_percent_sign_in_the_output_names_no_other_directory(
        self, insv_videos, tmp_path, layout
    ):
        """ffmpeg reads `%%` in an output path as `%`."""
        workspace = _new_workspace(tmp_path / "ws")
        other = workspace / "a%b" / "fisheye_left" / "frame_000001.jpg"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"another video")

        result = self._run(insv_videos[layout], workspace / "a%%b")

        assert other.read_bytes() == b"another video"
        assert result.exit_code == 0, result.output
        assert file_bytes(workspace / "a%%b").keys() == self._WRITTEN

    def test_a_refused_video_leaves_no_file(self, insv_videos, tmp_path):
        workspace = _new_workspace(tmp_path / "ws")
        before = file_bytes(workspace)
        result = self._run(insv_videos["single lens"], workspace)
        assert "Expected 2:1 aspect ratio" in result.output
        assert file_bytes(workspace) == before
        assert not list(workspace.glob("_insv2rig_frames_*"))

    def test_an_interrupted_run_is_refused_until_what_it_left_is_deleted(
        self, insv_videos, tmp_path, monkeypatch
    ):
        """Ctrl+C while the second frame is written removes the temporary
        directory and leaves the first frame, which the next run lists."""
        workspace = _new_workspace(tmp_path / "ws")
        before = file_bytes(workspace)

        def interrupted_write(path, image):
            if path.name == "frame_000002.jpg":
                raise KeyboardInterrupt
            write_image_rgb(path, image)

        with monkeypatch.context() as patch:
            patch.setattr(insv2rig, "write_image_rgb", interrupted_write)
            assert self._run(insv_videos["side by side"], workspace).exit_code == 1
        sensors = ["fisheye_left", "fisheye_right"]
        assert file_bytes(workspace).keys() - before.keys() == {
            f"{s}/frame_000001.jpg" for s in sensors
        }
        assert not list(workspace.glob("_insv2rig_frames_*"))

        result = self._run(insv_videos["side by side"], workspace)
        assert result.exit_code == 1
        listed = ", ".join(f"{s}/ (with frame_000001.jpg)" for s in sensors)
        assert f"already holds {listed}. Nothing was written." in result.output

        for sensor in sensors:
            shutil.rmtree(workspace / sensor)
        result = self._run(insv_videos["side by side"], workspace)
        assert result.exit_code == 0, result.output
        assert file_bytes(workspace).keys() - before.keys() == self._WRITTEN

    def test_an_interrupt_ends_ffmpeg(self, monkeypatch):
        """Ctrl+C while ffmpeg runs ends it before the temporary directory is
        deleted, which Windows refuses while ffmpeg has a file in it open."""
        started = []

        class Popen(subprocess.Popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                started.append(self)

        def interrupt_at_progress(message="", **_):
            if "frame=" in message:
                raise KeyboardInterrupt

        monkeypatch.setattr(insv2rig.subprocess, "Popen", Popen)
        monkeypatch.setattr(insv2rig.click, "echo", interrupt_at_progress)
        # Paced at the video's own speed, so it would run for 20 seconds.
        source = ["-re", "-f", "lavfi", "-i", "testsrc2=size=16x16:rate=5:duration=20"]
        args = ["ffmpeg", "-nostdin", "-stats_period", "0.1", *source, "-f", "null"]
        try:
            with pytest.raises(KeyboardInterrupt):
                insv2rig._run_ffmpeg([*args, "-"], label="Extracting frames")
            assert started[0].poll() is not None
        finally:
            started[0].kill()
            started[0].wait()


class TestInsv2rigCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["insv2rig", "--help"])
        assert result.exit_code == 0
        assert "insta360" in result.output.lower()

    def test_output_required(self, tmp_path):
        fake_insv = tmp_path / "test.insv"
        fake_insv.write_bytes(b"fake")
        runner = CliRunner()
        result = runner.invoke(main, ["insv2rig", str(fake_insv)])
        assert result.exit_code != 0


class TestInsv2rigCamrig:
    """`write_insv_camrig` builds the back-to-back fisheye `.camrig`."""

    def test_writes_a_valid_fisheye_360_rig(self, tmp_path):
        from sfmtool.rig.insv2rig import write_insv_camrig
        from sfmtool.fileio import read_camrig, verify_camrig

        camrig_path = tmp_path / "recording.camrig"
        write_insv_camrig(
            camrig_path,
            rig_name="insv2_x5",
            sensor_names=["fisheye_left", "fisheye_right"],
            frame_pattern="frame_%06d.jpg",
            camera_model="OPENCV_FISHEYE",
            camera_params=[1031.7, 1029.7, 1920.0, 1920.0, 0.042, -0.011, 0.01, -0.003],
            width=3840,
            height=3840,
            quaternions_wxyz=[[1, 0, 0, 0], [0, 0, 1, 0]],
            translations_xyz=[[0, 0, 0], [0, 0, -0.0307]],
            baseline_m=0.0307,
        )
        assert camrig_path.exists()
        valid, errors = verify_camrig(str(camrig_path))
        assert valid, errors

        data = read_camrig(str(camrig_path))
        meta = data["metadata"]
        assert meta["rig_type"] == "fisheye_360"
        assert meta["sensor_count"] == 2
        assert meta["camera_count"] == 1
        assert meta["rig_attributes"] == {"baseline_m": 0.0307}
        assert data["sensor_image_patterns"] == [
            "fisheye_left/frame_%06d.jpg",
            "fisheye_right/frame_%06d.jpg",
        ]
        cam = data["cameras"][0]
        assert cam["model"] == "OPENCV_FISHEYE"
        assert cam["width"] == 3840 and cam["height"] == 3840
        np.testing.assert_allclose(data["quaternions_wxyz"][1], [0, 0, 1, 0])
        np.testing.assert_allclose(data["translations_xyz"][1], [0, 0, -0.0307])

    def test_rejects_wrong_param_count(self, tmp_path):
        from sfmtool.rig.insv2rig import write_insv_camrig

        with pytest.raises(ValueError, match="expects 8 values"):
            write_insv_camrig(
                tmp_path / "bad.camrig",
                rig_name="insv2_x5",
                sensor_names=["fisheye_left", "fisheye_right"],
                frame_pattern="frame_%06d.jpg",
                camera_model="OPENCV_FISHEYE",
                camera_params=[1.0, 2.0, 3.0],
                width=3840,
                height=3840,
                quaternions_wxyz=[[1, 0, 0, 0], [0, 0, 1, 0]],
                translations_xyz=[[0, 0, 0], [0, 0, -0.0307]],
                baseline_m=0.0307,
            )


class TestInsv2rigProbe:
    """ffprobe now and then prints a description that is cut short."""

    def _cut_short(self, monkeypatch, times):
        """Cut the end off ffprobe's first `times` descriptions, and return
        the list that each run is added to."""
        run = insv2rig.run_for_output
        runs = []

        def cut(args):
            result = run(args)
            runs.append(args)
            if len(runs) <= times:
                result.stdout = result.stdout[:-12]
            return result

        monkeypatch.setattr(insv2rig, "run_for_output", cut)
        return runs

    def test_a_description_cut_short_is_asked_for_again(self, insv_videos, monkeypatch):
        runs = self._cut_short(monkeypatch, 1)
        streams = insv2rig._probe_video_streams(insv_videos["dual"])
        assert [(s["width"], s["height"]) for s in streams] == [(32, 32), (32, 32)]
        assert len(runs) >= 2

    def test_no_whole_description_is_an_error(self, insv_videos, tmp_path, monkeypatch):
        runs = self._cut_short(monkeypatch, 99)
        workspace = _new_workspace(tmp_path / "ws")
        before = file_bytes(workspace)
        result = CliRunner().invoke(
            main, ["insv2rig", str(insv_videos["dual"]), "-o", str(workspace)]
        )
        assert result.exit_code == 1
        assert "ffprobe printed no readable description" in result.output
        assert len(runs) == 3
        assert file_bytes(workspace) == before
