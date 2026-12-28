# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the flow command and flow visualization utilities."""

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.flow import compute_optical_flow as _rust_compute_optical_flow
from sfmtool.feature_match._flow_matching import _flow_match_pair, flow_match_sequential
from sfmtool.visualization._common import get_color_palette
from sfmtool.visualization._flow_display import (
    _find_nearest_within_tolerance,
    _flow_to_color,
    _resolve_recon_image_index,
    _save_output,
    _sift_paths_in_workspace,
)
from sfmtool import init_workspace
from sfmtool.cli import main

from ..conftest import link_directory


# =============================================================================
# Helpers
# =============================================================================


def _create_textured_image(width: int, height: int, seed: int = 42) -> np.ndarray:
    """Create a textured grayscale image with features suitable for optical flow."""
    rng = np.random.RandomState(seed)
    img = np.zeros((height, width), dtype=np.uint8)
    img[:] = (rng.rand(height, width) * 60 + 30).astype(np.uint8)

    for _ in range(50):
        cx = rng.randint(20, width - 20)
        cy = rng.randint(20, height - 20)
        r = rng.randint(5, 20)
        color = int(rng.randint(100, 255))
        cv2.circle(img, (cx, cy), r, color, -1)

    for _ in range(30):
        x1 = rng.randint(0, width - 40)
        y1 = rng.randint(0, height - 40)
        x2 = x1 + rng.randint(10, 40)
        y2 = y1 + rng.randint(10, 40)
        color = int(rng.randint(50, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    return img


def _shift_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift an image by (dx, dy) pixels using affine transform."""
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


# =============================================================================
# Unit tests: flow visualization utilities
# =============================================================================


class TestGetColorPalette:
    def test_count(self):
        colors = get_color_palette(10)
        assert len(colors) == 10

    def test_valid_rgb(self):
        colors = get_color_palette(5)
        for r, g, b in colors:
            assert 0 <= b <= 255
            assert 0 <= g <= 255
            assert 0 <= r <= 255

    def test_single(self):
        colors = get_color_palette(1)
        assert len(colors) == 1

    def test_deterministic(self):
        c1 = get_color_palette(8)
        c2 = get_color_palette(8)
        assert c1 == c2


class TestFlowToColor:
    def test_shape_and_dtype(self):
        flow_u = np.zeros((100, 200), dtype=np.float32)
        flow_v = np.zeros((100, 200), dtype=np.float32)
        result = _flow_to_color(flow_u, flow_v)
        assert result.shape == (100, 200, 3)
        assert result.dtype == np.uint8

    def test_zero_flow_is_white(self):
        flow_u = np.zeros((50, 50), dtype=np.float32)
        flow_v = np.zeros((50, 50), dtype=np.float32)
        result = _flow_to_color(flow_u, flow_v)
        # Zero magnitude → saturation=0, value=255 → white
        center = result[25, 25]
        assert center[0] == 255 and center[1] == 255 and center[2] == 255

    def test_rightward_flow_is_cyan(self):
        # Hue is 0 (red) at angle -pi, so rightward flow (angle 0) is half way
        # round, cyan: no red, full green and blue, in RGB order.
        flow_u = np.full((50, 50), 10.0, dtype=np.float32)
        result = _flow_to_color(flow_u, np.zeros_like(flow_u))
        r, g, b = (int(c) for c in result[25, 25])
        assert r < 10 and g > 240 and b > 240

    def test_nonzero_flow_has_color(self):
        flow_u = np.full((50, 50), 10.0, dtype=np.float32)
        flow_v = np.zeros((50, 50), dtype=np.float32)
        result = _flow_to_color(flow_u, flow_v)
        center = result[25, 25]
        # Should not be white (saturation > 0)
        assert not (center[0] == 255 and center[1] == 255 and center[2] == 255)


class TestFindNearestWithinTolerance:
    def test_exact_match(self):
        query = np.array([[10.0, 20.0]], dtype=np.float32)
        target = np.array([[10.0, 20.0], [100.0, 200.0]], dtype=np.float32)
        result = _find_nearest_within_tolerance(query, target, tolerance=1.0)
        assert 0 in result
        assert result[0][0] == 0  # matched to first target
        assert result[0][1] < 0.01  # near-zero distance

    def test_no_match_beyond_tolerance(self):
        query = np.array([[10.0, 20.0]], dtype=np.float32)
        target = np.array([[100.0, 200.0]], dtype=np.float32)
        result = _find_nearest_within_tolerance(query, target, tolerance=1.0)
        assert len(result) == 0

    def test_empty_arrays(self):
        empty = np.zeros((0, 2), dtype=np.float32)
        non_empty = np.array([[1.0, 2.0]], dtype=np.float32)
        assert _find_nearest_within_tolerance(empty, non_empty, 1.0) == {}
        assert _find_nearest_within_tolerance(non_empty, empty, 1.0) == {}

    def test_multiple_matches(self):
        query = np.array([[10.0, 10.0], [20.0, 20.0], [100.0, 100.0]], dtype=np.float32)
        target = np.array([[10.5, 10.5], [20.5, 20.5]], dtype=np.float32)
        result = _find_nearest_within_tolerance(query, target, tolerance=2.0)
        assert len(result) == 2
        assert 0 in result
        assert 1 in result
        assert 2 not in result


class TestResolveReconImageIndex:
    """`sfm flow -r` finds each image in the reconstruction by its path."""

    RIG_NAMES = [
        "fisheye_left/frame_01.jpg",
        "fisheye_left/frame_02.jpg",
        "fisheye_right/frame_01.jpg",
        "fisheye_right/frame_02.jpg",
    ]

    def test_workspace_relative_path_picks_the_right_sensor(self, tmp_path):
        left = tmp_path / "fisheye_left" / "frame_01.jpg"
        right = tmp_path / "fisheye_right" / "frame_01.jpg"
        assert _resolve_recon_image_index(self.RIG_NAMES, tmp_path, left) == 0
        assert _resolve_recon_image_index(self.RIG_NAMES, tmp_path, right) == 2

    def test_relative_input_path_is_resolved(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        image = Path("fisheye_left") / "frame_02.jpg"
        assert _resolve_recon_image_index(self.RIG_NAMES, tmp_path, image) == 1

    def test_image_in_workspace_but_not_in_reconstruction(self, tmp_path):
        other = tmp_path / "other" / "frame_01.jpg"
        with pytest.raises(ValueError, match="not in the reconstruction"):
            _resolve_recon_image_index(self.RIG_NAMES, tmp_path, other)

    @pytest.mark.parametrize("name", ["images/b.jpg", "images/x.jpg"])
    def test_image_outside_the_workspace_is_refused(self, tmp_path, name):
        """Whether or not an image of the reconstruction has its name."""
        workspace = tmp_path / "ws"
        outside = tmp_path / "copy" / name
        with pytest.raises(ValueError, match="outside the reconstruction's") as error:
            _resolve_recon_image_index(["images/b.jpg"], workspace, outside)
        assert str(outside) in str(error.value)
        assert str(workspace) in str(error.value)

    def test_links_in_and_into_the_workspace(self, tmp_path):
        """A folder of the workspace that links to storage outside it, and a
        link from outside to a folder of the workspace."""
        workspace, storage = tmp_path / "ws", tmp_path / "storage"
        (workspace / "frames").mkdir(parents=True)
        storage.mkdir()
        (storage / "a.jpg").touch()
        (workspace / "frames" / "a.jpg").touch()
        link_directory(storage, workspace / "linked")
        link_directory(workspace / "frames", tmp_path / "short")
        names = ["frames/a.jpg", "linked/a.jpg"]
        for image, index in (
            (workspace / "linked" / "a.jpg", 1),
            (tmp_path / "short" / "a.jpg", 0),
        ):
            assert _resolve_recon_image_index(names, workspace, image) == index
        with pytest.raises(ValueError, match="outside the reconstruction's"):
            _resolve_recon_image_index(names, workspace, storage / "a.jpg")

    def test_a_link_to_the_workspace_and_one_out_of_it(self, tmp_path):
        """Whichever of the image's path and the reconstruction's workspace is
        spelled through the link to the workspace."""
        workspace, storage = tmp_path / "ws", tmp_path / "storage"
        workspace.mkdir()
        storage.mkdir()
        (storage / "a.jpg").touch()
        link_directory(storage, workspace / "linked")
        short = tmp_path / "short"
        link_directory(workspace, short)
        names = ["a.jpg", "linked/a.jpg"]
        for root, image_root in ((workspace, short), (short, workspace)):
            image = image_root / "linked" / "a.jpg"
            assert _resolve_recon_image_index(names, root, image) == 1
            with pytest.raises(ValueError, match="but not in the reconstruction"):
                _resolve_recon_image_index(names[:1], root, image)

    def test_a_parent_directory_after_a_link_is_the_one_opened(self, tmp_path):
        """On Linux and macOS `linked/..` is the parent of the link's target,
        and on Windows the link's own directory."""
        (tmp_path / "deep" / "walk").mkdir(parents=True)
        for name in ("a.jpg", "deep/a.jpg"):
            (tmp_path / name).write_text(name)
        link_directory(tmp_path / "deep" / "walk", tmp_path / "linked")
        image = tmp_path / "linked" / ".." / "a.jpg"
        names = ["a.jpg", "deep/a.jpg"]
        index = _resolve_recon_image_index(names, tmp_path, image)
        assert names[index] == image.read_text()

        prefix = Path(init_workspace(tmp_path)["feature_prefix_dir"])
        [sift_path] = _sift_paths_in_workspace([image])
        directory = sift_path.parents[len(prefix.parts)]
        assert (directory / "a.jpg").read_text() == image.read_text()

    @pytest.mark.skipif(sys.platform != "win32", reason="paths tell case apart")
    def test_letter_case_is_ignored_on_windows(self, tmp_path):
        names = ["Images/A.jpg", "Images/B.jpg", "Images/b.jpg"]
        typed = Path(str(tmp_path).upper()) / "images"
        assert _resolve_recon_image_index(names, tmp_path, typed / "a.JPG") == 0
        # Names that differ only in letter case: the exact spelling decides.
        exact = tmp_path / "Images" / "b.jpg"
        assert _resolve_recon_image_index(names, tmp_path, exact) == 2
        with pytest.raises(ValueError, match="differ only in letter case"):
            _resolve_recon_image_index(names, tmp_path, typed / "b.JPG")

    def test_kerry_park_rig_sensors(self):
        from sfmtool.reconstruction import SfmrReconstruction

        workspace = (
            Path(__file__).resolve().parents[2] / "test-data" / "images" / "kerry_park"
        )
        recon = SfmrReconstruction.load(workspace / "kerry_park_ground_truth_v01.sfmr")
        names = list(recon.image_names)
        for sensor in ("fisheye_left", "fisheye_right"):
            image = workspace / sensor / "frame_01.jpg"
            idx = _resolve_recon_image_index(names, recon.workspace_dir, image)
            assert names[idx] == f"{sensor}/frame_01.jpg"


class TestSiftPathsInWorkspace:
    """`sfm flow` without `-r` needs both images in one workspace."""

    @pytest.fixture
    def prefix(self, tmp_path):
        (tmp_path / "ws" / "images").mkdir(parents=True)
        return init_workspace(tmp_path / "ws")["feature_prefix_dir"]

    def test_images_in_two_directories_of_one_workspace(self, tmp_path, prefix):
        paths = [tmp_path / "ws" / "images" / "a.jpg", tmp_path / "ws" / "b.jpg"]
        assert _sift_paths_in_workspace(paths) == [
            p.parent / prefix / f"{p.name}.sift" for p in paths
        ]

    def test_a_linked_folder_belongs_to_the_workspace_around_the_link(
        self, tmp_path, prefix
    ):
        storage = tmp_path / "storage"
        storage.mkdir()
        linked = tmp_path / "ws" / "linked"
        link_directory(storage, linked)
        images = tmp_path / "ws" / "images"
        paths = [linked / "a.jpg", images / "b.jpg"]
        for path in paths:
            path.touch()
        expected = [p.parent / prefix / f"{p.name}.sift" for p in paths]
        assert _sift_paths_in_workspace(paths) == expected
        # The other image through a link from outside into the workspace.
        link_directory(images, tmp_path / "short")
        found = _sift_paths_in_workspace([paths[0], tmp_path / "short" / "b.jpg"])
        assert found == [expected[0], images.resolve() / prefix / "b.jpg.sift"]

    def test_a_link_into_another_workspace_belongs_to_the_one_around_it(
        self, tmp_path, prefix
    ):
        images = tmp_path / "ws" / "images"
        around = tmp_path / "around"
        around.mkdir()
        shutil.copy(tmp_path / "ws" / ".sfm-workspace.json", around)
        link_directory(images, around / "linked")
        for name in ("a.jpg", "b.jpg"):
            (images / name).touch()
        with pytest.raises(ValueError, match="in different workspaces"):
            _sift_paths_in_workspace([around / "linked" / "a.jpg", images / "b.jpg"])

    def test_a_link_from_outside_into_the_workspace_is_followed(self, tmp_path, prefix):
        images = tmp_path / "ws" / "images"
        link_directory(images, tmp_path / "short")
        found = _sift_paths_in_workspace([tmp_path / "short/a.jpg", images / "b.jpg"])
        folder = (images / prefix).resolve()
        assert found == [folder / "a.jpg.sift", folder / "b.jpg.sift"]

    def test_a_path_that_climbs_out_of_the_workspace_is_outside_it(
        self, tmp_path, prefix
    ):
        climbs = tmp_path / "ws" / "images" / ".." / ".." / "other" / "a.jpg"
        with pytest.raises(ValueError, match="is in no workspace"):
            _sift_paths_in_workspace([climbs, climbs])


class TestSaveOutput:
    def test_side_by_side(self, tmp_path):
        vis1 = np.zeros((100, 200, 3), dtype=np.uint8)
        vis2 = np.ones((100, 200, 3), dtype=np.uint8) * 128
        output = tmp_path / "test.png"
        _save_output(vis1, vis2, output, side_by_side=True)
        assert output.exists()
        img = cv2.imread(str(output))
        assert img.shape[1] == 400  # side-by-side width

    def test_separate(self, tmp_path):
        vis1 = np.zeros((100, 200, 3), dtype=np.uint8)
        vis2 = np.ones((100, 200, 3), dtype=np.uint8) * 128
        output = tmp_path / "test.png"
        _save_output(vis1, vis2, output, side_by_side=False)
        assert (tmp_path / "test_A.png").exists()
        assert (tmp_path / "test_B.png").exists()

    def test_different_heights_side_by_side(self, tmp_path):
        vis1 = np.zeros((100, 200, 3), dtype=np.uint8)
        vis2 = np.ones((150, 200, 3), dtype=np.uint8) * 128
        output = tmp_path / "test.png"
        _save_output(vis1, vis2, output, side_by_side=True)
        assert output.exists()
        img = cv2.imread(str(output))
        assert img.shape[0] == 150  # max height


# =============================================================================
# Unit tests: flow match pair
# =============================================================================


class TestFlowMatchPair:
    """Test the core _flow_match_pair function."""

    def test_known_shift_finds_matches(self):
        """With a known horizontal shift, flow matching should find correct matches."""
        w, h = 200, 150
        dx, dy = 10.0, 0.0

        img1 = _create_textured_image(w, h, seed=42)
        img2 = _shift_image(img1, dx, dy)

        n_pts = 50
        rng = np.random.RandomState(99)
        positions1 = np.column_stack(
            [rng.uniform(30, w - 30, n_pts), rng.uniform(30, h - 30, n_pts)]
        ).astype(np.float32)

        positions2 = positions1.copy()
        positions2[:, 0] += dx
        positions2[:, 1] += dy

        descriptors1 = rng.randint(0, 256, (n_pts, 128), dtype=np.uint8)
        descriptors2 = descriptors1.copy()

        flow_u, flow_v = _rust_compute_optical_flow(img1, img2, preset="default")

        matches = _flow_match_pair(
            positions1,
            positions2,
            descriptors1,
            descriptors2,
            flow_u,
            flow_v,
            descriptor_threshold=100.0,
        )

        assert len(matches) > 0, "Should find at least some matches"
        assert matches.dtype == np.uint32
        assert matches.shape[1] == 2

        for src_idx, dst_idx in matches:
            assert src_idx == dst_idx, (
                f"Source {src_idx} matched to {dst_idx}, expected self-match"
            )

    def test_no_matches_with_unrelated_images(self):
        """Images with no relation should produce few or no matches."""
        w, h = 200, 150
        img1 = _create_textured_image(w, h, seed=42)
        img2 = _create_textured_image(w, h, seed=999)

        n_pts = 30
        rng = np.random.RandomState(99)
        positions1 = np.column_stack(
            [rng.uniform(20, w - 20, n_pts), rng.uniform(20, h - 20, n_pts)]
        ).astype(np.float32)
        positions2 = np.column_stack(
            [rng.uniform(20, w - 20, n_pts), rng.uniform(20, h - 20, n_pts)]
        ).astype(np.float32)

        descriptors1 = rng.randint(0, 256, (n_pts, 128), dtype=np.uint8)
        descriptors2 = rng.randint(0, 256, (n_pts, 128), dtype=np.uint8)

        flow_u, flow_v = _rust_compute_optical_flow(img1, img2, preset="fast")

        matches = _flow_match_pair(
            positions1,
            positions2,
            descriptors1,
            descriptors2,
            flow_u,
            flow_v,
            descriptor_threshold=50.0,
        )

        assert len(matches) <= 5, f"Expected few matches, got {len(matches)}"

    def test_empty_positions(self):
        """Empty position arrays should return empty matches."""
        flow_u = np.zeros((100, 100), dtype=np.float32)
        flow_v = np.zeros((100, 100), dtype=np.float32)

        matches = _flow_match_pair(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((10, 2), dtype=np.float32),
            np.zeros((0, 128), dtype=np.uint8),
            np.zeros((10, 128), dtype=np.uint8),
            flow_u,
            flow_v,
            descriptor_threshold=100.0,
        )

        assert len(matches) == 0
        assert matches.dtype == np.uint32

    def test_output_format(self):
        """Verify the output format: (M, 2) uint32 array."""
        w, h = 100, 100
        img1 = _create_textured_image(w, h, seed=42)
        img2 = _shift_image(img1, 5.0, 0.0)

        positions = np.array([[50.0, 50.0]], dtype=np.float32)
        positions2 = np.array([[55.0, 50.0]], dtype=np.float32)
        desc = np.zeros((1, 128), dtype=np.uint8)

        flow_u, flow_v = _rust_compute_optical_flow(img1, img2, preset="fast")

        matches = _flow_match_pair(
            positions,
            positions2,
            desc,
            desc,
            flow_u,
            flow_v,
            descriptor_threshold=200.0,
        )

        assert matches.ndim == 2
        assert matches.shape[1] == 2
        assert matches.dtype == np.uint32


# =============================================================================
# CLI tests
# =============================================================================


class TestFlowCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["flow", "--help"])
        assert result.exit_code == 0
        assert "Visualize optical flow" in result.output

    def test_pairs_dir_option_removed(self):
        """`--pairs-dir` was declared but silently dropped on the floor;
        removed so users don't build workflows around a no-op."""
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["flow", "a.jpg", "b.jpg", "--pairs-dir", "out_dir/"],
        )
        assert result.exit_code != 0
        assert "No such option" in result.output and "--pairs-dir" in result.output

    def test_non_sfmr_reconstruction_rejected(self, tmp_path):
        """Passing a non-.sfmr file as --reconstruction should error."""
        img = tmp_path / "img.jpg"
        recon = tmp_path / "recon.txt"
        img.write_bytes(b"fake")
        recon.write_bytes(b"fake")
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "flow",
                str(img),
                str(img),
                "-r",
                str(recon),
            ],
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    @pytest.mark.parametrize(
        "other, message",
        [
            ("ws/a.jpg", None),
            ("loose/b.jpg", "b.jpg' is in no workspace."),
            ("ws2/b.jpg", "in different workspaces"),
            ("ws/nested/b.jpg", "in different workspaces"),
        ],
    )
    def test_images_not_in_one_workspace_are_refused_before_any_work(
        self, tmp_path, other, message
    ):
        """The image files are not images, so reading one is another error."""
        for name in ("ws", "ws/nested", "ws2", "loose"):
            (tmp_path / name).mkdir()
            if name != "loose":
                init_workspace(tmp_path / name)
        first, second = tmp_path / "ws" / "a.jpg", tmp_path / other
        first.write_bytes(b"fake")
        second.write_bytes(b"fake")
        before = sorted(tmp_path.rglob("*"))
        for images in ((first, second), (second, first)):
            result = CliRunner().invoke(
                main,
                ["flow", *map(str, images), "--draw", str(tmp_path / "new" / "f.png")],
            )
            assert result.exit_code == 1
            if message is None:
                # One workspace, so the refusal is of what comes next.
                assert "SIFT file not found" in result.output
            else:
                assert message in result.output
                assert "sfm ws init" in result.output
                assert "Computing" not in result.output
        assert sorted(tmp_path.rglob("*")) == before

    def test_missing_image_errors(self, tmp_path):
        """Non-existent image paths should fail."""
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "flow",
                str(tmp_path / "nonexistent1.jpg"),
                str(tmp_path / "nonexistent2.jpg"),
            ],
        )
        assert result.exit_code != 0


class TestFlowE2E:
    """End-to-end tests using the Seoul Bull dataset."""

    def test_compare_with_reconstruction(self, seoul_bull_workspace, tmp_path):
        """`-r` finds both images by their workspace path and compares tracks,
        and `--draw` makes the missing directories of its three images."""
        image_dir = seoul_bull_workspace.parent / "test_17_image"
        images = sorted(image_dir.glob("*.jpg"))
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "flow",
                str(images[0]),
                str(images[1]),
                "--preset",
                "fast",
                "-r",
                str(seoul_bull_workspace),
                "--draw",
                str(tmp_path / "new" / "deeper" / "f.png"),
            ],
        )
        assert result.exit_code == 0, result.output
        drawn = {p.name for p in (tmp_path / "new" / "deeper").iterdir()}
        assert drawn == {"f_flow.png", "f_A.png", "f_B.png"}
        line = next(
            ln for ln in result.output.splitlines() if "SfMR correspondences:" in ln
        )
        assert int(line.split(":")[1]) > 0

    def test_same_file_name_elsewhere_in_workspace_is_refused(
        self, seoul_bull_workspace
    ):
        """A workspace image that is not in the reconstruction is an error,
        even when a reconstruction image has the same file name."""
        workspace_dir = seoul_bull_workspace.parent
        images = sorted((workspace_dir / "test_17_image").glob("*.jpg"))
        other_dir = workspace_dir / "other"
        other_dir.mkdir()
        copies = [shutil.copy(img, other_dir / img.name) for img in images[:2]]
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["flow", str(copies[0]), str(copies[1]), "-r", str(seoul_bull_workspace)],
        )
        assert result.exit_code != 0
        assert "not in the reconstruction" in result.output

    def test_image_outside_the_workspace_is_refused(
        self, seoul_bull_workspace_once, tmp_path
    ):
        """A file with the name of an image of the reconstruction is not that
        image. The files are not images, so reading one is another error."""
        images = sorted(
            (seoul_bull_workspace_once.parent / "test_17_image").glob("*.jpg")
        )
        outside = tmp_path / "test_17_image" / images[1].name
        outside.parent.mkdir()
        outside.write_bytes(b"fake")
        result = CliRunner().invoke(
            main,
            [
                "flow",
                str(images[0]),
                str(outside),
                "-r",
                str(seoul_bull_workspace_once),
                "--draw",
                str(tmp_path / "new" / "f.png"),
            ],
        )
        assert result.exit_code == 1
        assert f"'{outside}' is outside the reconstruction's" in result.output
        assert f"({seoul_bull_workspace_once.parent})" in result.output
        assert "Computing" not in result.output
        assert not (tmp_path / "new").exists()

    def test_a_sift_file_of_another_extraction_is_refused(self, seoul_bull_workspace):
        """The tracks' feature indexes are not rows of it. The image is not an
        image, so reading it is another error."""
        image_dir = seoul_bull_workspace.parent / "test_17_image"
        images = sorted(image_dir.glob("*.jpg"))
        sifts = [next(image_dir.rglob(f"{image.name}.sift")) for image in images]
        images[0].write_bytes(b"fake")
        args = ["flow", str(images[0]), str(images[1]), "-r", str(seoul_bull_workspace)]
        for changed in sifts[:2]:
            kept = changed.read_bytes()
            shutil.copy(sifts[5], changed)
            result = CliRunner().invoke(main, args)
            assert result.exit_code == 1
            assert f"{changed} is not the one the reconstruction" in result.output
            changed.write_bytes(kept)
        result = CliRunner().invoke(main, args)
        assert "is not the one" not in result.output

    def test_an_embedded_patches_reconstruction_is_refused(
        self, seoul_bull_ground_truth_sfmr
    ):
        """Before a photograph is read: the images are not images."""
        images = sorted(seoul_bull_ground_truth_sfmr.parent.glob("*.jpg"))[:2]
        for image in images:
            image.write_bytes(b"fake")
        args = ["flow", *map(str, images), "-r", str(seoul_bull_ground_truth_sfmr)]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2
        assert "requires a sift_files reconstruction" in result.output
        assert "embedded_patches" in result.output

    def test_nested_workspace_image_is_compared_by_the_reconstruction_features(
        self, seoul_bull_workspace
    ):
        """An image of the reconstruction in a workspace nested in its own has
        the features the reconstruction records, not the nested workspace's."""
        image_dir = seoul_bull_workspace.parent / "test_17_image"
        marker = json.loads(
            (seoul_bull_workspace.parent / ".sfm-workspace.json").read_text()
        )
        marker["feature_prefix_dir"] = "features/other"
        (image_dir / ".sfm-workspace.json").write_text(json.dumps(marker))
        images = sorted(image_dir.glob("*.jpg"))
        args = ["flow", str(images[0]), str(images[1]), "--preset", "fast"]
        result = CliRunner().invoke(main, args)
        assert "SIFT file not found" in result.output
        assert "other" in result.output
        result = CliRunner().invoke(main, [*args, "-r", str(seoul_bull_workspace)])
        assert result.exit_code == 0, result.output
        assert "SfMR correspondences:" in result.output

    def test_flow_match_adjacent(self, isolated_seoul_bull_17_images, tmp_path):
        """Flow matching on adjacent Seoul Bull frames should produce matches."""
        image_paths = isolated_seoul_bull_17_images[:5]
        workspace_dir = image_paths[0].parent

        from sfmtool.sift.extract import image_files_to_sift_files

        init_workspace(workspace_dir, domain_size_pooling=True)
        sift_paths = image_files_to_sift_files(image_paths, feature_tool="colmap")

        all_matches = flow_match_sequential(
            image_paths=image_paths,
            sift_paths=sift_paths,
            preset="default",
            window_size=2,
        )

        assert len(all_matches) > 0, "Should find matches on real images"

        for (i, j), matches in all_matches.items():
            if j - i == 1:
                assert len(matches) >= 5, (
                    f"Pair ({i}, {j}) has only {len(matches)} matches"
                )


class TestFlowSequenceOrder:
    def test_sequence_is_sorted_by_workspace_relative_path(self, tmp_path, monkeypatch):
        """The flow matcher sees the images in path order, not listing order."""
        from sfmtool.feature_match import _flow_matching
        from sfmtool.feature_match._run import _run_flow_matching

        names = ["cam_b/frame_01.jpg", "cam_a/frame_02.jpg", "cam_a/frame_01.jpg"]
        image_paths = [tmp_path / n for n in names]
        sift_paths = [tmp_path / (n + ".sift") for n in names]

        seen = {}

        def fake_flow_match_sequential(image_paths, sift_paths, **kwargs):
            seen["images"] = list(image_paths)
            seen["sifts"] = list(sift_paths)
            return {}

        monkeypatch.setattr(
            _flow_matching, "flow_match_sequential", fake_flow_match_sequential
        )

        _run_flow_matching(
            image_paths, sift_paths, tmp_path, tmp_path / "database.db", tmp_path
        )

        expected = sorted(names)
        assert [p.relative_to(tmp_path).as_posix() for p in seen["images"]] == expected
        assert [p.relative_to(tmp_path).as_posix() for p in seen["sifts"]] == [
            n + ".sift" for n in expected
        ]
