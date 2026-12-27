# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for epipolar geometry visualization."""

import sys
from types import SimpleNamespace

import click
import numpy as np
import pytest
from click.testing import CliRunner
from deadline.job_attachments.models import PathFormat

from sfmtool.visualization._common import get_color_palette
from sfmtool.feature_match._geometry import get_fundamental_matrix
from sfmtool.visualization._epipolar_display import (
    _curve_anchor_depths,
    _draw_epipolar_line,
    _draw_polyline,
)
from sfmtool.analysis import epipolar_curves
from sfmtool.geometry import CameraIntrinsics, RotQuaternion

from .conftest import link_directory


# ===== Color Palette Tests =====


class TestGetColorPalette:
    def test_correct_count(self):
        colors = get_color_palette(10)
        assert len(colors) == 10

    def test_valid_rgb_tuples(self):
        colors = get_color_palette(10)
        for color in colors:
            assert len(color) == 3
            assert all(0 <= c <= 255 for c in color)

    def test_distinct_colors(self):
        colors = get_color_palette(10)
        colors_array = np.array(colors)
        std_dev = np.std(colors_array, axis=0)
        assert np.all(std_dev > 10), "Colors should have some variation"

    def test_single_color(self):
        colors = get_color_palette(1)
        assert len(colors) == 1

    def test_tuples_are_in_rgb_order(self):
        # Hue 0 at 0.9 saturation and value is red: its first channel leads.
        assert (229, 22, 22) in get_color_palette(3)

    def test_deterministic(self):
        colors1 = get_color_palette(5)
        colors2 = get_color_palette(5)
        assert colors1 == colors2


# ===== Fundamental Matrix Tests =====


class TestComputeFundamentalMatrix:
    def test_rank_2(self):
        K1 = np.array([[1000, 0, 500], [0, 1000, 500], [0, 0, 1]], dtype=float)
        K2 = K1.copy()
        R1 = np.eye(3)
        t1 = np.array([0.0, 0.0, 0.0])
        R2 = np.eye(3)
        t2 = np.array([1.0, 0.0, 0.0])

        F = get_fundamental_matrix(K1, R1, t1, K2, R2, t2)

        assert F.shape == (3, 3)
        rank = np.linalg.matrix_rank(F)
        assert rank == 2

    def test_not_zero(self):
        K = np.array([[1000, 0, 500], [0, 1000, 500], [0, 0, 1]], dtype=float)
        R1 = np.eye(3)
        t1 = np.zeros(3)
        R2 = np.eye(3)
        t2 = np.array([1.0, 0.0, 0.0])

        F = get_fundamental_matrix(K, R1, t1, K, R2, t2)
        assert np.abs(F).max() > 1e-6

    def test_epipolar_constraint(self):
        """A 3D point projected into both cameras should satisfy x2^T F x1 = 0."""
        K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=float)
        R1 = np.eye(3)
        t1 = np.zeros(3)
        R2 = np.eye(3)
        t2 = np.array([0.5, 0.0, 0.0])

        F = get_fundamental_matrix(K, R1, t1, K, R2, t2)

        # A point at [0, 0, 5] in world coords
        P = np.array([0.0, 0.0, 5.0])
        p1 = K @ (R1 @ P + t1)
        p1 = p1 / p1[2]
        p2 = K @ (R2 @ P + t2)
        p2 = p2 / p2[2]

        residual = p2 @ F @ p1
        assert abs(residual) < 1e-8


# ===== Epipolar Line Drawing Tests =====


class TestDrawEpipolarLine:
    def test_horizontal_line(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        line = np.array([0, 1, -50])  # y = 50
        _draw_epipolar_line(img, line, (255, 255, 255), 1)
        assert img[50, 100, 0] > 0  # Line should pass through (100, 50)

    def test_vertical_line(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        line = np.array([1, 0, -100])  # x = 100
        _draw_epipolar_line(img, line, (255, 255, 255), 1)
        assert img[50, 100, 0] > 0

    def test_line_outside_image(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        line = np.array([0, 1, -500])  # y = 500, outside image
        _draw_epipolar_line(img, line, (255, 255, 255), 1)
        assert img.sum() == 0  # No pixels drawn

    @pytest.mark.parametrize("y, row", [(-0.3, 0), (99.4, 99), (-0.6, None)])
    def test_line_in_the_outer_half_of_a_border_pixel(self, y, row):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        _draw_epipolar_line(img, np.array([0.0, 1.0, -y]), (255, 255, 255), 1)
        rows = np.flatnonzero(img[:, :, 0].any(axis=1)).tolist()
        assert rows == ([] if row is None else [row])

    def test_line_through_a_corner(self):
        """A line that meets two borders at one corner still reaches the third."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        line = np.array([1.0, 1.0, -199.6])  # x + y = 199.6
        _draw_epipolar_line(img, line, (255, 255, 255), 1)
        assert img[50, 145:155, 0].any()
        assert np.count_nonzero(img[:, :, 0]) >= 99


class TestDrawPolyline:
    def test_draws_polyline(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        polyline = np.array([[10.0, 100.0], [100.0, 100.0], [190.0, 100.0]])
        _draw_polyline(img, polyline, (255, 255, 255), 1)
        assert img[100, 100, 0] > 0

    def test_too_short_polyline_noop(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        _draw_polyline(img, np.array([[10.0, 10.0]]), (255, 255, 255), 1)
        assert img.sum() == 0


class TestCurveAnchorDepths:
    def test_point_at_infinity_keeps_the_baseline_seed(self, seoul_bull_sfmr_only):
        """A finite track point seeds its depth; a point at infinity has no
        depth, so its feature keeps the baseline length, as an unmatched
        feature does."""
        from sfmtool.reconstruction import SfmrReconstruction

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        xyzw = recon.positions_xyzw.copy()
        # Camera 1 sits at the origin looking down -Z; point 1 is 5 in front
        # of it, and point 0 is the direction straight ahead, which the old
        # depth formula read as a point 1 in front.
        xyzw[0] = [0.0, 0.0, -1.0, 0.0]
        xyzw[1] = [0.0, 0.0, -5.0, 1.0]
        recon = recon.clone_with_changes(positions=xyzw)

        depths = _curve_anchor_depths(
            recon,
            np.array([0, 1, -1], dtype=np.int64),
            np.eye(3),
            np.zeros(3),
            np.eye(3),
            np.array([-2.0, 0.0, 0.0]),
        )

        np.testing.assert_allclose(depths, [2.0, 5.0, 2.0])


class TestEpipolarCurves:
    @staticmethod
    def _pinhole(width=640, height=480, f=500.0):
        return CameraIntrinsics(
            "PINHOLE",
            width,
            height,
            {
                "focal_length_x": f,
                "focal_length_y": f,
                "principal_point_x": width / 2,
                "principal_point_y": height / 2,
            },
        )

    def test_curve_satisfies_fundamental_constraint_pinhole(self):
        cam = self._pinhole()
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        t1 = np.zeros(3)
        t2 = np.array([1.0, 0.0, 0.0])
        pts1 = np.array([[400.0, 305.0], [250.0, 180.0]])
        anchors = np.array([5.0, 5.0])
        curves = epipolar_curves(
            pts1,
            anchors,
            cam,
            q_identity,
            t1,
            cam,
            q_identity,
            t2,
        )
        assert len(curves) == 2

        K = cam.intrinsic_matrix()
        R = RotQuaternion.from_wxyz_array(q_identity).to_rotation_matrix()
        F = get_fundamental_matrix(K, R, t1, K, R, t2)
        for p1, curve in zip(pts1, curves):
            assert len(curve) >= 2
            p1h = np.array([p1[0], p1[1], 1.0])
            for q in curve:
                residual = np.array([q[0], q[1], 1.0]) @ F @ p1h
                assert abs(residual) < 1e-6

    def test_curve_passes_through_true_correspondence(self):
        cam = self._pinhole()
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        R = np.eye(3)
        t1 = np.zeros(3)
        t2 = np.array([0.4, 0.1, 0.0])
        # z < 0: the point is genuinely in front of the canonical cameras (which
        # look down -Z). Project through the camera model so the correspondence
        # matches the canonical projection the epipolar-curve sampler uses.
        P = np.array([0.3, -0.2, -5.0])
        p1 = np.array(cam.ray_to_pixel((R @ P + t1).tolist()))
        p2 = np.array(cam.ray_to_pixel((R @ P + t2).tolist()))
        curves = epipolar_curves(
            np.array([p1]),
            np.array([5.0]),
            cam,
            q_identity,
            t1,
            cam,
            q_identity,
            t2,
        )
        curve = curves[0]
        assert len(curve) > 0
        # Adaptive sampling emits sparse vertices on near-straight regions, so
        # check distance to polyline segments (not just vertices).
        dists = []
        for i in range(len(curve) - 1):
            a, b = curve[i], curve[i + 1]
            d = b - a
            len2 = d @ d
            if len2 < 1e-12:
                dists.append(np.linalg.norm(p2 - a))
                continue
            tparam = np.clip(((p2 - a) @ d) / len2, 0.0, 1.0)
            proj = a + tparam * d
            dists.append(np.linalg.norm(p2 - proj))
        assert min(dists) < 1.0

    def test_zero_baseline_returns_empty(self):
        cam = self._pinhole()
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        t = np.zeros(3)
        curves = epipolar_curves(
            np.array([[400.0, 300.0]]),
            np.array([5.0]),
            cam,
            q_identity,
            t,
            cam,
            q_identity,
            t,
        )
        assert len(curves) == 1
        assert len(curves[0]) == 0

    def test_anchor_length_mismatch_raises(self):
        cam = self._pinhole()
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        t1 = np.zeros(3)
        t2 = np.array([1.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="anchor_depths length"):
            epipolar_curves(
                np.array([[400.0, 300.0], [200.0, 100.0]]),
                np.array([5.0]),  # wrong length
                cam,
                q_identity,
                t1,
                cam,
                q_identity,
                t2,
            )

    def test_vertices_inside_image_rectangle(self):
        cam = self._pinhole()
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        t1 = np.zeros(3)
        t2 = np.array([0.4, 0.2, 0.0])
        pts1 = np.array([[400.0, 305.0], [120.0, 360.0]])
        anchors = np.array([5.0, 5.0])
        curves = epipolar_curves(
            pts1,
            anchors,
            cam,
            q_identity,
            t1,
            cam,
            q_identity,
            t2,
        )
        for curve in curves:
            if len(curve) == 0:
                continue
            assert (curve[:, 0] >= 0).all() and (curve[:, 0] < cam.width).all()
            assert (curve[:, 1] >= 0).all() and (curve[:, 1] < cam.height).all()


# ===== Intrinsic Matrix Tests =====


class TestIntrinsicMatrix:
    def test_pinhole(self):
        camera = CameraIntrinsics(
            "PINHOLE",
            1920,
            1080,
            {
                "focal_length_x": 1000.0,
                "focal_length_y": 1000.0,
                "principal_point_x": 960.0,
                "principal_point_y": 540.0,
            },
        )
        K = camera.intrinsic_matrix()
        expected = np.array(
            [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]
        )
        np.testing.assert_allclose(K, expected)

    def test_simple_radial(self):
        camera = CameraIntrinsics(
            "SIMPLE_RADIAL",
            1920,
            1080,
            {
                "focal_length": 1000.0,
                "principal_point_x": 960.0,
                "principal_point_y": 540.0,
                "radial_distortion_k1": 0.1,
            },
        )
        K = camera.intrinsic_matrix()
        expected = np.array(
            [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]
        )
        np.testing.assert_allclose(K, expected)


# ===== Rectification Tests =====


class TestStereoRectification:
    def test_compute_rectification(self):
        import pycolmap
        from sfmtool.visualization._rectification import compute_stereo_rectification

        cam1 = pycolmap.Camera(
            model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240]
        )
        cam2 = pycolmap.Camera(
            model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240]
        )

        R_rel = np.eye(3)
        t_rel = np.array([1.0, 0.0, 0.0])

        rect = compute_stereo_rectification(cam1, cam2, cam1, cam2, R_rel, t_rel)

        assert rect.K1.shape == (3, 3)
        assert rect.K2.shape == (3, 3)
        assert rect.R1_rect.shape == (3, 3)
        assert rect.R2_rect.shape == (3, 3)
        assert rect.P1.shape == (3, 4)
        assert rect.P2.shape == (3, 4)
        assert rect.Q.shape == (4, 4)

    def test_rectify_points(self):
        import pycolmap
        from sfmtool.visualization._rectification import compute_stereo_rectification

        cam = pycolmap.Camera(
            model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240]
        )

        R_rel = np.eye(3)
        t_rel = np.array([1.0, 0.0, 0.0])

        rect = compute_stereo_rectification(cam, cam, cam, cam, R_rel, t_rel)

        # Principal point should map close to itself
        pts = np.array([[320.0, 240.0]])
        rect_pts = rect.rectify_points_1(pts)
        assert rect_pts.shape == (1, 2)


# ===== Resolve Image Name Tests =====


class TestResolveImageName:
    WALKS = ["walk1/frame_01.jpg", "walk1/frame_02.jpg", "walk2/frame_01.jpg"]

    @staticmethod
    def resolve(given, names, workspace="nowhere"):
        from sfmtool._commands.epipolar import resolve_image_name

        recon = SimpleNamespace(image_names=names, workspace_dir=str(workspace))
        return resolve_image_name(given, recon)

    @pytest.mark.parametrize(
        "given, expected",
        [
            ("walk2/frame_01.jpg", "walk2/frame_01.jpg"),
            ("walk2\\frame_01.jpg", "walk2/frame_01.jpg"),
            ("frame_02.jpg", "walk1/frame_02.jpg"),
            ("2", "walk1/frame_02.jpg"),
            ("002", "walk1/frame_02.jpg"),
            # Paths that end with a whole image name.
            ("D:/old/walk2/frame_01.jpg", "walk2/frame_01.jpg"),
            ("../walk2/frame_01.jpg", "walk2/frame_01.jpg"),
            ("walk2/x/../frame_01.jpg", "walk2/frame_01.jpg"),
        ],
    )
    def test_forms_that_give_one_image(self, given, expected):
        assert self.resolve(given, self.WALKS) == expected

    @pytest.mark.parametrize("given", ["frame_01.jpg", "1"])
    def test_several_matches_are_an_error_that_lists_them(self, given):
        with pytest.raises(click.ClickException, match="ambiguous") as error:
            self.resolve(given, self.WALKS)
        message = error.value.message
        assert [n for n in self.WALKS if n in message] == [
            "walk1/frame_01.jpg",
            "walk2/frame_01.jpg",
        ]

    def test_the_end_of_an_image_name_keeps_its_directory(self):
        names = ["images/left/f_1.jpg", "images/right/f_1.jpg"]
        assert self.resolve("right/f_1.jpg", names) == "images/right/f_1.jpg"

    def test_the_longest_image_name_a_path_ends_with_wins(self):
        names = ["f_1.jpg", "a/f_1.jpg", "b/a/f_1.jpg"]
        assert self.resolve("D:/old/b/a/f_1.jpg", names) == "b/a/f_1.jpg"

    def test_an_image_that_has_all_of_the_path_wins(self):
        """The path also ends with the other images' whole names."""
        names = ["f_1.jpg", "left/f_1.jpg", "images/up/left/f_1.jpg"]
        assert self.resolve("up/left/f_1.jpg", names) == names[2]

    @pytest.mark.parametrize("name", ["frame_01.jpg", "7"])
    def test_a_whole_image_name_wins(self, name):
        names = [f"walk1/{name}", name, "walk2/frame_07.jpg"]
        assert self.resolve(name, names) == name

    @pytest.mark.parametrize(
        "given",
        [
            "99",
            "frame_99.jpg",
            "FRAME_02.jpg",
            # A directory that is not the image's, and part of one that is.
            "walk2/frame_02.jpg",
            "D:/old/walk2/frame_02.jpg",
            "1/frame_02.jpg",
            "old_walk1/frame_02.jpg",
            # Paths from the current directory, where there is no such image.
            "./frame_02.jpg",
            "x/../frame_02.jpg",
        ],
    )
    def test_no_match(self, given):
        with pytest.raises(click.ClickException, match="not found"):
            self.resolve(given, self.WALKS)

    def test_a_path_from_the_current_directory(self, tmp_path, monkeypatch):
        """Read from `sub`, the path means `sub`'s image, although another
        image's name ends the same way."""
        names = ["old/walk1/f_1.jpg", "sub/walk1/f_1.jpg"]
        directory = tmp_path / "sub" / "walk1"
        directory.mkdir(parents=True)
        monkeypatch.chdir(directory.parent)
        for given in (
            "walk1/f_1.jpg",
            "./walk1/f_1.jpg",
            "walk1\\f_1.jpg",
            str(directory / "f_1.jpg"),
        ):
            assert self.resolve(given, names, tmp_path) == names[1]
        monkeypatch.chdir(directory)
        assert self.resolve("./f_1.jpg", names, tmp_path) == names[1]
        with pytest.raises(click.ClickException, match="ambiguous"):
            self.resolve("f_1.jpg", names, tmp_path)

    def test_a_path_through_a_link_into_the_workspace(self, tmp_path):
        """The file's own image, although the path ends with another's name."""
        names = ["a/f_1.jpg", "sub/a/f_1.jpg"]
        workspace = tmp_path / "workspace"
        (workspace / "sub" / "a").mkdir(parents=True)
        (workspace / "sub" / "a" / "f_1.jpg").touch()
        link_directory(workspace / "sub", tmp_path / "link")
        given = str(tmp_path / "link" / "a" / "f_1.jpg")
        assert self.resolve(given, names, workspace) == names[1]

    def test_an_image_in_a_linked_directory_is_itself(self, tmp_path):
        """Following the link would give the other image."""
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "f_1.jpg").touch()
        link_directory(tmp_path / "a", tmp_path / "b")
        given = str(tmp_path / "b" / "f_1.jpg")
        assert self.resolve(given, ["a/f_1.jpg", "b/f_1.jpg"], tmp_path) == "b/f_1.jpg"

    def test_a_file_of_the_workspace_that_is_no_image_is_refused(
        self, tmp_path, monkeypatch
    ):
        """An image's name ends with the path, which leads to another file."""
        names = ["old/walk2/f_1.jpg"]
        (tmp_path / "walk2").mkdir()
        monkeypatch.chdir(tmp_path)
        assert self.resolve("walk2/f_1.jpg", names, tmp_path) == names[0]
        (tmp_path / "walk2" / "f_1.jpg").touch()
        with pytest.raises(click.ClickException, match="not found"):
            self.resolve("walk2/f_1.jpg", names, tmp_path)

    @pytest.mark.parametrize("name", ["f_1.jpg", "a/f_1.jpg"])
    def test_a_path_in_the_workspace_is_no_path_from_elsewhere(self, tmp_path, name):
        """Nothing is at the path, which ends with the image's name."""
        given = str(tmp_path / "old" / "a" / "f_1.jpg")
        with pytest.raises(click.ClickException, match="not found"):
            self.resolve(given, [name], tmp_path)

    def test_a_path_from_elsewhere_is_no_image_at_the_root(self, tmp_path):
        with pytest.raises(click.ClickException, match="not found"):
            self.resolve(str(tmp_path / "f_1.jpg"), ["f_1.jpg"])

    @pytest.mark.skipif(sys.platform != "win32", reason="letter case counts")
    def test_the_letter_case_of_a_path_on_windows(self, tmp_path):
        given = str(tmp_path / "A" / "F_1.JPG")
        assert self.resolve(given, ["a/f_1.jpg"], tmp_path) == "a/f_1.jpg"
        with pytest.raises(click.ClickException, match="ambiguous"):
            self.resolve(given, ["a/f_1.jpg", "a/F_1.jpg"], tmp_path)

    def test_an_empty_argument_is_named_in_the_error(self):
        with pytest.raises(click.ClickException, match="Image '' not found"):
            self.resolve("", self.WALKS)


# ===== get_image_hint_message Tests =====


class TestGetImageHintMessage:
    def test_basic_message(self):
        from sfmtool._sfmr_naming import get_image_hint_message

        class FakeRecon:
            image_names = ["test/img_001.jpg", "test/img_002.jpg"]

        msg = get_image_hint_message(FakeRecon())
        assert "Image in reconstruction" in msg

    def test_missing_image_message(self):
        from sfmtool._sfmr_naming import get_image_hint_message

        class FakeRecon:
            image_names = ["test/img_001.jpg", "test/img_002.jpg"]

        msg = get_image_hint_message(FakeRecon(), "img_003.jpg")
        assert "not found" in msg

    def test_similar_names_suggestion(self):
        from sfmtool._sfmr_naming import get_image_hint_message

        class FakeRecon:
            image_names = ["test/img_001.jpg", "test/img_002.jpg"]

        msg = get_image_hint_message(FakeRecon(), "img_001.jpg")
        assert "Did you mean" in msg

    def test_a_long_list_of_similar_names_is_cut(self):
        from sfmtool._sfmr_naming import get_image_hint_message

        recon = SimpleNamespace(image_names=[f"d{i}/f_1.jpg" for i in range(40)])
        message = get_image_hint_message(recon, "x/f_1.jpg")
        assert message.count("  - ") == 12
        assert "and 28 more" in message

    def test_images_that_share_a_file_name_are_each_listed_once(self):
        from sfmtool._sfmr_naming import get_image_hint_message

        recon = SimpleNamespace(image_names=["a/img_001.jpg", "b/img_001.jpg"])
        lines = get_image_hint_message(recon, "img_01.jpg").splitlines()
        suggested = [line for line in lines if line.startswith("  - ")]
        assert suggested == ["  - a/img_001.jpg", "  - b/img_001.jpg"]


# ===== CLI Tests =====


class TestEpipolarCLI:
    def test_help(self):
        from sfmtool.cli import main

        runner = CliRunner()
        result = runner.invoke(main, ["epipolar", "--help"])
        assert result.exit_code == 0
        assert "epipolar" in result.output.lower()

    def test_side_by_side_help_describes_other_suffix(self):
        """The `--side-by-side` help previously said `(_A and _B)` while
        `--draw` and the spec said `_other`. The actual file naming is
        `_other`; this pins the help text against future drift."""
        from sfmtool.cli import main

        runner = CliRunner()
        result = runner.invoke(main, ["epipolar", "--help"])
        assert result.exit_code == 0
        assert "_other" in result.output
        assert "_A and _B" not in result.output

    def test_image_hint_uses_forward_slashes(
        self, seoul_bull_sfmr_only, monkeypatch, tmp_path
    ):
        """The hint listing a reconstruction's images writes its patterns with
        "/" as the image names do, even on a host whose separator is a
        backslash. The host is made to look like Windows, so the test checks
        that on every platform."""
        from sfmtool.cli import main

        monkeypatch.setattr(
            PathFormat, "get_host_path_format", classmethod(lambda cls: cls.WINDOWS)
        )
        result = CliRunner().invoke(
            main,
            ["epipolar", str(seoul_bull_sfmr_only), "--draw", str(tmp_path / "e.png")],
        )
        assert "Missing argument 'IMAGE1'" in result.output

        lines = result.output.splitlines()
        pattern_line = lines[lines.index("Image in reconstruction:") + 1]
        assert pattern_line == (
            "  test_17_image/seoul_bull_sculpture_%02d.jpg (17 files, sequence 1-17)"
        )

    def test_non_sfmr_rejected(self, tmp_path):
        from sfmtool.cli import main

        runner = CliRunner()
        input_file = tmp_path / "input.txt"
        input_file.write_text("hello")
        result = runner.invoke(
            main,
            ["epipolar", str(input_file), "img1.jpg", "img2.jpg", "--draw", "out.png"],
        )
        assert result.exit_code != 0
        assert (
            "sfmr" in result.output.lower() or "sfmr" in str(result.exception).lower()
        )

    def test_rectify_undistort_mutually_exclusive(self, tmp_path):
        from sfmtool.cli import main

        runner = CliRunner()
        sfmr_file = tmp_path / "test.sfmr"
        sfmr_file.write_text("dummy")
        result = runner.invoke(
            main,
            [
                "epipolar",
                str(sfmr_file),
                "img1.jpg",
                "img2.jpg",
                "--draw",
                str(tmp_path / "out.png"),
                "--rectify",
                "--undistort",
            ],
        )
        assert result.exit_code != 0
        assert (
            "mutually exclusive" in result.output.lower()
            or "mutually exclusive" in str(result.exception).lower()
        )

    def test_pairs_dir_exclusive_with_images(self, tmp_path):
        from sfmtool.cli import main

        runner = CliRunner()
        sfmr_file = tmp_path / "test.sfmr"
        sfmr_file.write_text("dummy")
        result = runner.invoke(
            main,
            [
                "epipolar",
                str(sfmr_file),
                "img1.jpg",
                "img2.jpg",
                "--pairs-dir",
                str(tmp_path / "pairs"),
            ],
        )
        assert result.exit_code != 0

    def test_sweep_window_without_features_rejected(self, tmp_path):
        from sfmtool.cli import main

        runner = CliRunner()
        sfmr_file = tmp_path / "test.sfmr"
        sfmr_file.write_text("dummy")
        result = runner.invoke(
            main,
            [
                "epipolar",
                str(sfmr_file),
                "img1.jpg",
                "img2.jpg",
                "--draw",
                str(tmp_path / "out.png"),
                "--sweep-window-size",
                "50",
            ],
        )
        assert result.exit_code != 0


# ===== E2E Tests =====


class TestEpipolarE2E:
    def test_the_command_prints_the_whole_image_names(self, seoul_bull_workspace):
        from sfmtool.cli import main

        out = seoul_bull_workspace.parent / "e.png"
        args = ["epipolar", str(seoul_bull_workspace), "1"]
        args += ["seoul_bull_sculpture_02.jpg", "--draw", str(out)]
        result = CliRunner().invoke(main, [*args, "--max-features", "5"])
        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        assert "  Image 1: test_17_image/seoul_bull_sculpture_01.jpg" in lines
        assert "  Image 2: test_17_image/seoul_bull_sculpture_02.jpg" in lines

    def test_an_image_of_another_directory_is_refused(self, seoul_bull_workspace):
        from sfmtool.cli import main

        out = seoul_bull_workspace.parent / "e.png"
        args = ["epipolar", str(seoul_bull_workspace), "1"]
        args += ["walk2/seoul_bull_sculpture_02.jpg", "--draw", str(out)]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1
        assert "'walk2/seoul_bull_sculpture_02.jpg' not found" in result.output
        assert "  - test_17_image/seoul_bull_sculpture_02.jpg" in result.output
        assert not out.exists()

    def test_draw_epipolar_visualization(self, seoul_bull_workspace):
        """Test drawing epipolar visualization with a real reconstruction."""
        import cv2

        from sfmtool.visualization._epipolar_display import draw_epipolar_visualization
        from sfmtool.reconstruction import SfmrReconstruction

        sfmr_path = seoul_bull_workspace
        workspace_dir = sfmr_path.parent
        recon = SfmrReconstruction.load(sfmr_path)

        image_names = recon.image_names
        assert len(image_names) >= 2

        output_path = workspace_dir / "epipolar_test.png"

        draw_epipolar_visualization(
            recon=recon,
            image1_name=image_names[0],
            image2_name=image_names[1],
            output_path=str(output_path),
            max_features=10,
        )

        assert output_path.exists()
        img = cv2.imread(str(output_path))
        assert img is not None
        assert img.shape[0] > 0 and img.shape[1] > 0

    def test_draw_side_by_side(self, seoul_bull_workspace):
        """Test side-by-side epipolar visualization."""
        import cv2

        from sfmtool.visualization._epipolar_display import draw_epipolar_visualization
        from sfmtool.reconstruction import SfmrReconstruction

        sfmr_path = seoul_bull_workspace
        workspace_dir = sfmr_path.parent
        recon = SfmrReconstruction.load(sfmr_path)

        image_names = recon.image_names
        output_path = workspace_dir / "epipolar_sbs.png"

        draw_epipolar_visualization(
            recon=recon,
            image1_name=image_names[0],
            image2_name=image_names[1],
            output_path=str(output_path),
            max_features=5,
            side_by_side=True,
        )

        assert output_path.exists()
        img = cv2.imread(str(output_path))
        assert img is not None
        # Side-by-side should be wider than a single image
        single_img = cv2.imread(str(workspace_dir / image_names[0]))
        if single_img is not None:
            assert img.shape[1] > single_img.shape[1]

    def test_unreadable_image_on_rectify_path_raises(
        self, seoul_bull_workspace, monkeypatch
    ):
        """`--rectify` reports an unreadable image as a ValueError."""
        import pycolmap

        from sfmtool.visualization._epipolar_display import draw_epipolar_visualization
        from sfmtool.reconstruction import SfmrReconstruction

        sfmr_path = seoul_bull_workspace
        workspace_dir = sfmr_path.parent
        recon = SfmrReconstruction.load(sfmr_path)
        image_names = recon.image_names

        monkeypatch.setattr(pycolmap.Bitmap, "read", lambda *args, **kwargs: None)

        with pytest.raises(ValueError, match="Could not read image files"):
            draw_epipolar_visualization(
                recon=recon,
                image1_name=image_names[0],
                image2_name=image_names[1],
                output_path=str(workspace_dir / "epipolar_unreadable.png"),
                rectify=True,
            )
