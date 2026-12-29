# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Where `sfm epipolar` draws its marks, which pairs it refuses, and what it
draws from an `embedded_patches` reconstruction."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_image_rgb, write_image_rgb
from sfmtool.geometry import CameraIntrinsics, RotQuaternion
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.sift.file import get_sift_path_from_recon
from sfmtool.visualization import _epipolar_display as display
from sfmtool.visualization._common import get_color_palette
from sfmtool.visualization._rectification import compute_stereo_rectification
from sfmtool.workspace import NOT_PHOTOGRAPHS_MARKER

MODES = ("--no-rectify", "--undistort", "--rectify")


def _epipolar(sfmr: Path, *options: str):
    return CliRunner().invoke(main, ["epipolar", str(sfmr), *options])


def _pinhole(focal: float, size: int = 200) -> CameraIntrinsics:
    """A pinhole camera of square pictures, with the axis at the middle."""
    parameters = {"focal_length_x": focal, "focal_length_y": focal}
    parameters |= {"principal_point_x": size / 2, "principal_point_y": size / 2}
    return CameraIntrinsics("PINHOLE", size, size, parameters)


def test_a_default_marker_and_curve_are_on_the_pixel_that_covers_the_point():
    # Image 2 is to the side of image 1, so the epipolar curves are rows.
    recon = SimpleNamespace(
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]] * 2),
        translations=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        point_is_at_infinity=np.zeros(0, dtype=bool),
    )
    points = [np.array([[120.7, 110.7]]), np.array([[60.7, 142.8]])]
    pictures = {}
    for draw_lines in (False, True):
        pictures[draw_lines] = [np.zeros((200, 200, 3), np.uint8) for _ in points]
        display._draw_on_original(
            *pictures[draw_lines],
            recon,
            _pinhole(100.0),
            _pinhole(400.0),
            display._PairPoses.from_recon(recon, 0, 1),
            *points,
            np.array([-1]),
            [(255, 0, 0)],
            feature_size=1,
            line_thickness=1,
            draw_lines=draw_lines,
        )
    for marker, curve, point in zip(pictures[False], pictures[True], points):
        rows, columns = np.nonzero(marker[:, :, 0])
        x, y = np.floor(point[0]).astype(int)
        assert (columns.mean(), rows.mean()) == (x, y)
        # Away from the marker, the curve covers one row.
        away = np.delete(curve[:, :, 0], [x - 1, x, x + 1], axis=1)
        assert np.flatnonzero(away.any(axis=1)).tolist() == [y]


def test_undistorted_marks_at_a_pixel_border_are_on_the_pixel_after_it():
    """Pixel 11 covers [11, 12), so a position of exactly 11 is on it."""
    pictures = [np.zeros((200, 200, 3), np.uint8) for _ in range(2)]
    recon = SimpleNamespace(
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]] * 2),
        translations=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    points = [np.array([[11.0, 13.0]]), np.array([[12.0, 15.0]])]
    display._draw_undistorted(
        *pictures,
        _pinhole(100.0),
        _pinhole(100.0),
        display._PairPoses.from_recon(recon, 0, 1),
        *points,
        [(255, 0, 0)],
        feature_size=0,
        line_thickness=1,
        draw_lines=False,
    )
    for picture, point in zip(pictures, points):
        assert np.argwhere(picture[:, :, 0]).tolist() == [[point[0, 1], point[0, 0]]]
    # Row number 10.5 is the border between pixels 10 and 11.
    line = np.zeros((20, 20, 3), np.uint8)
    display._draw_epipolar_line(line, np.array([0.0, 1.0, -10.5]), (255, 0, 0))
    assert np.flatnonzero(line[:, :, 0].any(axis=1)).tolist() == [11]


def _turned(degrees: float) -> np.ndarray:
    """The rotation by an angle about the vertical axis."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_a_rectified_picture_shows_a_point_where_rectify_points_puts_it():
    camera = _pinhole(300.0, 400)
    # Image 2 is turned by 40 degrees and in front of image 1 as much as beside
    # it, so rectification turns and scales both pictures.
    views = compute_stereo_rectification(
        camera, camera, _turned(40), np.array([-1.0, 0.2, 0.7])
    )
    point = np.array([[230.5, 180.5]])
    y, x = np.mgrid[0:400, 0:400] + 0.5
    # Weights that fall off smoothly, whose centroid is the point.
    photograph = 255 * np.exp(-((x - 230.5) ** 2 + (y - 180.5) ** 2) / 50)
    for view in views:
        picture = view.rectify_image(photograph.astype(np.float32))
        shown = np.array([(x * picture).sum(), (y * picture).sum()]) / picture.sum()
        assert np.abs(shown - view.rectify_points(point)[0]).max() < 0.1


def test_rectified_pictures_hold_both_whole_pictures():
    """Also of cameras that turn towards each other, whose shared points OpenCV's
    own projection leaves out of view, and of pictures of two sizes."""
    parameters = {"focal_length_x": 200.0, "focal_length_y": 220.0}
    parameters |= {"principal_point_x": 150.0, "principal_point_y": 70.0}
    pinholes = _pinhole(150.0), CameraIntrinsics("PINHOLE", 300, 150, parameters)
    views = compute_stereo_rectification(
        *pinholes, _turned(50), np.array([-1.0, 0.1, 0.5])
    )
    corners = []
    for view, pinhole in zip(views, pinholes):
        w, h = pinhole.width, pinhole.height
        assert (view.width, view.height) == (300, 200)
        corners.append(view.rectify_points(np.array([[0, 0], [w, 0], [w, h], [0, h]])))
    low, high = np.min(corners, axis=(0, 1)), np.max(corners, axis=(0, 1))
    assert (low > -1e-6).all()
    assert (high < np.array([300, 200]) + 1e-6).all()
    # They fill the width or the height.
    assert np.isclose((high - low) / [300, 200], 1.0).any()


@pytest.mark.parametrize(
    "degrees, translation",
    [
        (0, [0.0, 0.0, -1.0]),  # straight ahead
        (0, [0.3, 0.0, -1.0]),  # ahead, with the epipole inside the pictures
        (120, [-1.0, 0.0, 1.0]),  # turned too far apart
        # The epipole is just outside the pictures, which a sliver would show.
        (0, [0.68, 0.0, -1.0]),
    ],
)
def test_a_pair_that_no_rectified_view_shows_is_not_rectified(degrees, translation):
    camera = _pinhole(150.0)
    args = camera, camera, _turned(degrees), np.array(translation)
    assert compute_stereo_rectification(*args) is None


@pytest.fixture
def embedded_pairs(seoul_bull_ground_truth_sfmr) -> Path:
    """An `embedded_patches` reconstruction of four images, with photographs."""
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    assert recon.feature_source == "embedded_patches"
    recon = recon.subset_by_image_indices(np.arange(4, dtype=np.uint32))
    recon = recon.filter_points_by_mask(np.asarray(recon.observation_counts) >= 2)
    recon.save(seoul_bull_ground_truth_sfmr)
    return seoul_bull_ground_truth_sfmr


@pytest.mark.parametrize("at_infinity", [False, True])
def test_embedded_keypoints_are_drawn(embedded_pairs, tmp_path, at_infinity):
    """Each shared point is marked at both keypoints, also when all the points
    are at infinity, and every mode draws them."""
    recon = SfmrReconstruction.load(embedded_pairs)
    images = np.asarray(recon.track_image_indexes)
    track_points = np.asarray(recon.track_point_indexes)
    shared = np.intersect1d(track_points[images == 0], track_points[images == 1])[:6]
    mask = np.zeros(recon.point_count, dtype=bool)
    mask[shared] = True
    recon = recon.filter_points_by_mask(mask)
    if at_infinity:
        positions = np.array(recon.positions_xyzw)
        positions[:, :3] /= np.linalg.norm(positions[:, :3], axis=1, keepdims=True)
        positions[:, 3] = 0.0
        recon = recon.clone_with_changes(positions=positions)
        assert np.asarray(recon.point_is_at_infinity).all()
    recon.save(embedded_pairs)
    camera = recon.cameras[0]
    black = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    for name in recon.image_names[:2]:
        cv2.imwrite(str(embedded_pairs.parent / name), black)

    for mode in MODES:
        out = tmp_path / f"{mode}.png"
        options = ("--side-by-side", "--feature-size", "1", "--no-lines", mode)
        result = _epipolar(embedded_pairs, "1", "2", *options, "--draw", str(out))
        assert result.exit_code == 0, result.output
        assert "Visualized 6 shared features" in result.output
        if mode == "--no-rectify":
            pictures = np.split(read_image_rgb(out), 2, axis=1)

    images = np.asarray(recon.track_image_indexes)
    colors = get_color_palette(6)
    for i, picture in enumerate(pictures):
        keypoints = np.asarray(recon.keypoints_xy)[images == i]
        assert len(keypoints) == 6
        for (x, y), color in zip(np.floor(keypoints).astype(int), colors):
            assert tuple(picture[y, x]) == color


def test_a_rectified_picture_shows_the_photograph(embedded_pairs, tmp_path):
    recon = SfmrReconstruction.load(embedded_pairs)
    out = tmp_path / "e.png"
    options = ("--rectify", "--no-lines", "--max-features", "1", "--side-by-side")
    result = _epipolar(embedded_pairs, "1", "3", *options, "--draw", str(out))
    assert result.exit_code == 0, result.output
    views = [display._UndistortedView.from_recon(recon, i) for i in (0, 2)]
    poses = display._PairPoses.from_recon(recon, 0, 2)
    rectified = compute_stereo_rectification(
        views[0].pinhole, views[1].pinhole, *poses.relative_pose_cv()
    )
    y, x = np.mgrid[20:460:5, 20:250:5].reshape(2, -1)
    pictures = np.split(read_image_rgb(out).astype(int), 2, axis=1)
    for i, view, rectify, picture in zip((0, 2), views, rectified, pictures):
        photograph = read_image_rgb(embedded_pairs.parent / recon.image_names[i])
        points = view.undistort_points(np.column_stack([x, y]) + 0.5)
        columns, rows = np.floor(rectify.rectify_points(points)).astype(int).T
        difference = np.abs(picture[rows, columns] - photograph[y, x].astype(int))
        # Between a pixel and its place in a resampled picture; a grey picture
        # or one with its channels exchanged is off by 20 or more.
        assert np.median(difference, axis=0).max() < 10


def test_a_pair_with_one_camera_ahead_of_the_other_is_not_rectified(
    embedded_pairs, tmp_path
):
    """The error comes before anything is written, and `--undistort` draws it."""
    recon = SfmrReconstruction.load(embedded_pairs)
    # Image 2 looks where image 1 does, from 1 unit ahead.
    quaternions = np.array(recon.quaternions_wxyz)
    translations = np.array(recon.translations)
    quaternions[1] = quaternions[0]
    translations[1] = translations[0] + [0.0, 0.0, 1.0]
    recon.clone_with_changes(
        quaternions_wxyz=quaternions, translations=translations
    ).save(embedded_pairs)
    out = tmp_path / "out" / "e.png"
    result = _epipolar(embedded_pairs, "1", "2", "--rectify", "--draw", str(out))
    assert result.exit_code == 1
    assert "no rectified view shows both" in result.output
    assert not out.parent.exists()
    result = _epipolar(embedded_pairs, "1", "2", "--undistort", "--draw", str(out))
    assert result.exit_code == 0, result.output


def test_a_sweep_of_an_embedded_patches_reconstruction_is_refused(
    embedded_pairs, tmp_path
):
    out = tmp_path / "out"
    for options in (("1", "2", "--draw", str(out / "e.png")), ("--pairs-dir", out)):
        sweep = ("--sweep-with-max-features", "100")
        result = _epipolar(embedded_pairs, *map(str, options), *sweep)
        assert result.exit_code == 2
        assert "requires a sift_files reconstruction" in result.output
        assert "embedded_patches" in result.output
        assert not out.exists()


def test_a_photograph_of_another_size_is_refused(embedded_pairs, tmp_path):
    """In every mode, before anything is written. `--pairs-dir` still draws the
    pairs that the photograph is not in."""
    photograph = embedded_pairs.parent / "seoul_bull_sculpture_02.jpg"
    write_image_rgb(photograph, read_image_rgb(photograph)[::2, ::2].copy())
    message = "seoul_bull_sculpture_02.jpg is 135x240 but its camera is 270x480"
    out = tmp_path / "out"
    for mode in MODES:
        for pair in (("1", "2"), ("2", "3")):
            result = _epipolar(
                embedded_pairs, *pair, mode, "--draw", str(out / "e.png")
            )
            assert result.exit_code == 1
            assert message in result.output
            assert not out.exists()

    result = _epipolar(embedded_pairs, "--pairs-dir", str(out))
    assert result.exit_code == 1
    assert result.output.count(message) == 2
    assert "Drew 2 of 4 images" in result.output
    assert sorted(path.name for path in out.iterdir()) == [
        NOT_PHOTOGRAPHS_MARKER,
        "seoul_bull_sculpture_03.png",
        "seoul_bull_sculpture_04.png",
    ]


def test_a_sift_file_of_another_extraction_is_refused(seoul_bull_workspace, tmp_path):
    """In every mode, before anything is written, whichever image of the pair it
    is of. `--pairs-dir` still draws the pairs that the image is not in."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    recon = recon.subset_by_image_indices(np.arange(4, dtype=np.uint32))
    recon = recon.filter_points_by_mask(np.asarray(recon.observation_counts) >= 2)
    recon.save(seoul_bull_workspace)
    changed = get_sift_path_from_recon(recon, recon.image_names[1])
    # With more features, so that no index of a track is out of its range.
    shutil.copy(get_sift_path_from_recon(recon, recon.image_names[0]), changed)
    message = f"{changed} is not the one the reconstruction was built from"
    out = tmp_path / "out"
    sweep = ("--sweep-with-max-features", "50")
    for pair, mode in (
        (("1", "2"), ("--no-rectify",)),
        (("2", "3"), ("--no-rectify",)),
        (("1", "2"), ("--undistort",)),
        (("1", "2"), ("--rectify",)),
        (("1", "2"), sweep),
        (("2", "3"), sweep),
    ):
        result = _epipolar(
            seoul_bull_workspace, *pair, *mode, "--draw", str(out / "e.png")
        )
        assert result.exit_code == 1, (pair, mode)
        assert message in result.output
        assert not out.exists()

    options = ("--pairs-dir", str(out), "--max-features", "5")
    result = _epipolar(seoul_bull_workspace, *options)
    assert result.exit_code == 1
    assert result.output.count(message) == 2
    assert "Drew 2 of 4 images" in result.output
    assert sorted(path.name for path in out.iterdir()) == [
        NOT_PHOTOGRAPHS_MARKER,
        "seoul_bull_sculpture_03.png",
        "seoul_bull_sculpture_04.png",
    ]


# The unit of a reconstruction is arbitrary, and a geographic frame has large
# coordinates.
@pytest.mark.parametrize(
    "scale, offset", [(1.0, 0.0), (1e-12, 0.0), (1e6, 0.0), (1.0, 5e6)]
)
def test_one_camera_centre_has_no_epipolar_lines(
    embedded_pairs, tmp_path, scale, offset
):
    """Images 1 and 2 as solved have a baseline at any scale. With image 2 at
    image 1's centre, up to rounding error, `--rectify` refuses them and
    `--undistort` draws no line."""
    recon = SfmrReconstruction.load(embedded_pairs)
    offset = offset * np.array([0.3, 0.8, 0.1])
    rotations = [
        RotQuaternion.from_wxyz_array(q).to_rotation_matrix()
        for q in recon.quaternions_wxyz
    ]
    centres = [-r.T @ t * scale + offset for r, t in zip(rotations, recon.translations)]
    positions = np.array(recon.positions_xyzw)
    finite = positions[:, 3] != 0
    positions[finite, :3] = positions[finite, :3] * scale + offset

    def write(centres):
        translations = [-r @ c for r, c in zip(rotations, centres)]
        recon.clone_with_changes(
            translations=np.array(translations), positions=positions
        ).save(embedded_pairs)

    def draw(*options):
        out = tmp_path / "e.png"
        out.unlink(missing_ok=True)
        options = ("--side-by-side", "--max-features", "8", *options)
        result = _epipolar(embedded_pairs, "1", "2", *options, "--draw", str(out))
        return result, read_image_rgb(out) if out.exists() else None

    write(centres)
    result, picture = draw("--rectify")
    assert result.exit_code == 0, result.output
    assert (draw("--undistort")[1] != draw("--undistort", "--no-lines")[1]).any()

    write([centres[0], centres[0], *centres[2:]])
    result, picture = draw("--rectify")
    assert result.exit_code == 1
    assert "no baseline to rectify by" in result.output
    assert picture is None
    result, picture = draw("--undistort")
    assert result.exit_code == 0, result.output
    assert (picture == draw("--undistort", "--no-lines")[1]).all()
