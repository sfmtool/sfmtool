# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What `sfm epipolar --undistort` and `--rectify` draw, measured in the
pictures they write.

The photographs of a pair are replaced by black ones with a white disc at each
feature of a few tracks. In the picture of the pair, a feature's marker must
then lie on its disc, and the epipolar line of the other image's feature, which
has the marker's colour, must pass through it.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import (
    SiftFile,
    read_image_rgb,
    read_sift,
    write_image_rgb,
    write_sift,
)
from sfmtool.geometry import CameraIntrinsics, RotQuaternion
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.sift.file import get_sift_path_from_recon
from sfmtool.visualization import _epipolar_display as display
from sfmtool.visualization._common import get_color_palette

from .conftest import SEOUL_BULL_DIR

TRACK_COUNT = 6
DISC_RADIUS = 4


def _refit(recon, model: str, **kwargs):
    cameras = [camera.refit(model, **kwargs)[0] for camera in recon.cameras]
    return recon.clone_with_changes(cameras=cameras)


def _with_adjusted_images(recon):
    """`recon` with the bull's `_v02` camera and, on images 0 and 1, every part
    of an intrinsic adjustment, each large enough to move a feature by several
    pixels."""
    reference = SfmrReconstruction.load(
        SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    )
    rows = {
        "focal_adjustments": [0.03, -0.03],
        "principal_point_adjustments_xy": [[0.05, -0.04], [-0.04, 0.05]],
        "radial_bspline_adjustments": [[0.02, 0.03], [-0.02, -0.03]],
        "rolling_shutter_rates_xyz": [[0.03, 0.02, 0.04], [-0.02, 0.03, -0.04]],
    }
    columns = {}
    for name, pair in rows.items():
        columns[name] = np.zeros_like(getattr(reference, name))
        columns[name][:2] = pair
    return recon.clone_with_changes(
        cameras=reference.cameras,
        per_image_adjustments=reference.per_image_adjustments,
        rolling_shutter_scanlines=reference.rolling_shutter_scanlines,
        **columns,
    )


CAMERAS = {
    "simple_radial": ("bull", lambda recon: recon),
    "pinhole": ("bull", lambda recon: _refit(recon, "PINHOLE")),
    "sfmtool_pinhole_adjusted": ("bull", _with_adjusted_images),
    "sfmtool_fisheye": ("kerry", lambda recon: recon),
    "opencv_fisheye": (
        "kerry",
        lambda recon: _refit(recon, "OPENCV_FISHEYE", theta_fit_deg=80.0),
    ),
}


def _workspace(source: Path, tmp_path: Path) -> Path:
    """A copy of the first two images' files of the workspace of `source`."""
    recon = SfmrReconstruction.load(source)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copy(source.parent / ".sfm-workspace.json", workspace)
    for i in (0, 1):
        sift = get_sift_path_from_recon(recon, recon.image_names[i])
        for path in (source.parent / recon.image_names[i], sift):
            copy = workspace / path.relative_to(source.parent)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, copy)
    shutil.copy(source, workspace / "recon.sfmr")
    return workspace / "recon.sfmr"


def _pair_features(recon) -> tuple[np.ndarray, list[np.ndarray]]:
    """The points images 0 and 1 share, and where each image sees them."""
    points = np.asarray(recon.track_point_indexes)
    images = np.asarray(recon.track_image_indexes)
    features = np.asarray(recon.track_feature_indexes)
    shared = np.intersect1d(points[images == 0], points[images == 1])
    pixels = []
    for i in (0, 1):
        with SiftFile(get_sift_path_from_recon(recon, recon.image_names[i])) as sift:
            positions = np.asarray(sift.read_positions(), dtype=np.float64)
        rows = [features[(images == i) & (points == p)][0] for p in shared]
        pixels.append(positions[rows])
    return shared, pixels


def _epipolar_planes(recon, pixels: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The unit normals of the epipolar planes of image 0's rays, and how far,
    in radians, image 1's rays are from them, through the images' own
    intrinsics."""
    rays, centres = [], []
    for i in (0, 1):
        rotation = RotQuaternion.from_wxyz_array(
            recon.quaternions_wxyz[i]
        ).to_rotation_matrix()
        rays.append(recon.image_intrinsics(i).pixel_to_ray_batch(pixels[i]) @ rotation)
        centres.append(-rotation.T @ recon.translations[i])
    normals = np.cross(rays[0], centres[1] - centres[0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals, np.arcsin(np.abs(np.sum(normals * rays[1], axis=1)))


def _with_a_few_tracks(recon):
    """`recon` cut down to `TRACK_COUNT` tracks of images 0 and 1, and where
    each image sees them.

    The features of the tracks are moved, in the `.sift` files, to where the
    images see the tracks' points exactly. Neither their discs nor their
    epipolar lines lie on each other, and they lie within 50° of the axis,
    where the pinhole of a fisheye camera can show them.
    """
    shared, _ = _pair_features(recon)
    positions = np.asarray(recon.positions)[shared]
    size = np.array([recon.cameras[0].width, recon.cameras[0].height])
    good = np.ones(len(shared), dtype=bool)
    pixels = []
    for i in (0, 1):
        rotation = RotQuaternion.from_wxyz_array(recon.quaternions_wxyz[i])
        rays = positions @ rotation.to_rotation_matrix().T + recon.translations[i]
        seen = recon.image_intrinsics(i).ray_to_pixel_batch(rays)
        good &= -rays[:, 2] > np.linalg.norm(rays, axis=1) * np.cos(np.radians(50))
        good &= np.all((seen > 30) & (seen < size - 30), axis=1)
        pixels.append(seen)
    normals, _ = _epipolar_planes(recon, pixels)

    chosen: list[int] = []
    for k in np.flatnonzero(good):
        apart = all(
            np.linalg.norm(at[k] - at[c]) > 5 * DISC_RADIUS
            for at in pixels
            for c in chosen
        ) and all(abs(normals[k] @ normals[c]) < np.cos(np.radians(3)) for c in chosen)
        if apart and len(chosen) < TRACK_COUNT:
            chosen.append(int(k))
    assert len(chosen) == TRACK_COUNT

    track_points = np.asarray(recon.track_point_indexes)
    hashes = list(recon.sift_content_hashes)
    for i in (0, 1):
        path = get_sift_path_from_recon(recon, recon.image_names[i])
        sift = read_sift(path)
        moved = np.array(sift["positions_xy"])
        for k in chosen:
            row = (recon.track_image_indexes == i) & (track_points == shared[k])
            moved[recon.track_feature_indexes[row][0]] = pixels[i][k]
        keys = ("feature_tool_metadata", "metadata", "affine_shapes")
        keys += ("descriptors", "thumbnail_y_x_rgb")
        path.unlink()
        write_sift(path, {"positions_xy": moved, **{key: sift[key] for key in keys}})
        with SiftFile(path) as reader:
            hashes[i] = bytes.fromhex(reader.content_hash["content_xxh128"])
    recon = recon.clone_with_changes(sift_content_hashes=hashes)

    mask = np.zeros(recon.point_count, dtype=bool)
    mask[shared[chosen]] = True
    return recon.filter_points_by_mask(mask), [at[chosen] for at in pixels]


def _write_discs(path: Path, centres: np.ndarray, width: int, height: int) -> None:
    """A black photograph with a white disc at each centre."""
    y, x = np.mgrid[0:height, 0:width] + 0.5
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for cx, cy in centres:
        image[np.hypot(x - cx, y - cy) < DISC_RADIUS] = 255
    write_image_rgb(path, image)


def _epipolar(sfmr: Path, *options: str, mode: str = "--undistort"):
    result = CliRunner().invoke(main, ["epipolar", str(sfmr), mode, *options])
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture
def discs(request, tmp_path):
    """The reconstruction file of the camera named, its photographs replaced by
    discs at the features of its tracks."""
    dataset, change = CAMERAS[request.param]
    source = request.getfixturevalue(
        {"bull": "seoul_bull_workspace_once", "kerry": "kerry_park_workspace_once"}[
            dataset
        ]
    )
    sfmr = _workspace(source, tmp_path)
    recon, pixels = _with_a_few_tracks(change(SfmrReconstruction.load(sfmr)))
    camera = recon.cameras[0]
    for i in (0, 1):
        photograph = sfmr.parent / recon.image_names[i]
        _write_discs(photograph, pixels[i], camera.width, camera.height)
    recon.save(sfmr)
    return sfmr


@pytest.mark.parametrize(
    "discs, mode",
    [(camera, "--undistort") for camera in CAMERAS]
    + [
        (camera, "--rectify") for camera, (data, _) in CAMERAS.items() if data == "bull"
    ],
    indirect=["discs"],
)
def test_markers_lie_on_their_features_and_lines_pass_through_them(
    discs, mode, tmp_path
):
    """In a rectified pair, the line of two matching features is one row of both
    pictures."""
    names = SfmrReconstruction.load(discs).image_names[:2]
    pictures = {}
    for lines in ("--no-lines", "--draw-lines"):
        out = tmp_path / f"{lines}.png"
        options = ("--side-by-side", "--feature-size", "1", lines)
        _epipolar(discs, *names, "--draw", str(out), *options, mode=mode)
        pictures[lines] = np.split(read_image_rgb(out).astype(int), 2, axis=1)

    colors = get_color_palette(TRACK_COUNT)
    off_disc, off_line = [], []
    marker_rows, line_rows = [], []
    for markers, lines in zip(pictures["--no-lines"], pictures["--draw-lines"]):
        # What is not black is a disc and the marker drawn on it. A marker off
        # its disc is a component of its own, of 5 pixels.
        _, _, stats, centroids = cv2.connectedComponentsWithStats(
            (markers.max(axis=2) > 100).astype(np.uint8)
        )
        disc_centres = centroids[1:][stats[1:, cv2.CC_STAT_AREA] > 20]
        discs_marked = set()
        for color in colors:
            y, x = np.nonzero((markers == color).all(axis=2))
            assert len(x) > 0
            marker = np.array([x.mean(), y.mean()])
            marker_rows.append(marker[1])
            to_discs = np.linalg.norm(disc_centres - marker, axis=1)
            off_disc.append(to_discs.min())
            discs_marked.add(to_discs.argmin())

            y, x = np.nonzero((lines == color).all(axis=2))
            line_rows.append(np.unique(y[np.abs(x - marker[0]) > 5]))
            line = np.column_stack([x, y]) - marker
            line = line[np.linalg.norm(line, axis=1) > 5]
            assert len(line) > 40
            middle = line.mean(axis=0)
            normal = np.linalg.svd(line - middle)[2][1]
            assert np.abs((line - middle) @ normal).max() < 1.5, "a straight line"
            off_line.append(abs(middle @ normal))
        assert len(discs_marked) == TRACK_COUNT
    assert len(off_disc) == len(off_line) == 2 * TRACK_COUNT
    assert max(off_disc) < 1
    assert max(off_line) < 1
    if mode == "--rectify":
        halves = zip(marker_rows[:TRACK_COUNT], marker_rows[TRACK_COUNT:])
        # The features are exact matches, so they are on one row up to rounding
        # error, which can put them on two sides of the border between two rows.
        assert max(abs(row1 - row2) for row1, row2 in halves) <= 1
        for rows1, rows2 in zip(line_rows[:TRACK_COUNT], line_rows[TRACK_COUNT:]):
            assert len(rows1) == 1 and (rows1 == rows2).all()


def test_pairs_dir_draws_the_picture_of_a_single_pair(kerry_park_workspace, tmp_path):
    """Every image is drawn, and a picture is the one `--draw` gives."""
    recon = SfmrReconstruction.load(kerry_park_workspace)
    out = tmp_path / "pairs"
    output = _epipolar(kerry_park_workspace, "--pairs-dir", str(out))
    assert f"Drew {recon.image_count} of {recon.image_count} images" in output
    assert "Error" not in output

    names = ("fisheye_left/frame_01.jpg", "fisheye_left/frame_02.jpg")
    single = tmp_path / "single.png"
    _epipolar(kerry_park_workspace, *names, "--draw", str(single))
    picture = out / "fisheye_left" / "frame_01.png"
    assert picture.read_bytes() == single.read_bytes()


def test_only_features_inside_both_pictures_are_drawn(kerry_park_workspace, tmp_path):
    """`--max-features` picks from the features both pictures show, and the
    others are counted."""
    recon = SfmrReconstruction.load(kerry_park_workspace)
    _, pixels = _pair_features(recon)
    inside = np.ones(len(pixels[0]), dtype=bool)
    for i in (0, 1):
        # The picture's pinhole has the camera's focal length and centre.
        camera = recon.cameras[recon.camera_indexes[i]]
        rays = recon.image_intrinsics(i).pixel_to_ray_batch(pixels[i])
        xy = rays[:, :2] / -rays[:, 2:] * [1, -1] * camera.focal_lengths
        xy += camera.principal_point
        inside &= (rays[:, 2] < 0) & np.all((xy >= 0) & (xy < camera.width), axis=1)
    outside = np.count_nonzero(~inside)
    assert outside > 10 and inside.sum() > 10

    names = recon.image_names[:2]
    out = str(tmp_path / "few.png")
    output = _epipolar(
        kerry_park_workspace, *names, "--draw", out, "--max-features", "10"
    )
    assert f"Leaving out {outside} of {len(inside)} shared features" in output
    assert "Visualized 10 shared features" in output


def test_a_pair_with_no_feature_in_the_pictures_is_refused(
    kerry_park_workspace, tmp_path
):
    recon = SfmrReconstruction.load(kerry_park_workspace)
    shared, pixels = _pair_features(recon)
    rays = recon.image_intrinsics(0).pixel_to_ray_batch(pixels[0])
    mask = np.zeros(recon.point_count, dtype=bool)
    mask[shared[rays[:, 2] > -np.cos(np.radians(80))]] = True
    assert mask.any()
    recon.filter_points_by_mask(mask).save(kerry_park_workspace)

    out = tmp_path / "out" / "none.png"
    result = CliRunner().invoke(
        main,
        ["epipolar", str(kerry_park_workspace), *recon.image_names[:2]]
        + ["--undistort", "--draw", str(out)],
    )
    assert result.exit_code == 1
    assert "lies inside both undistorted pictures" in result.output
    assert not out.parent.exists()


def test_a_panorama_is_refused_before_anything_is_written(
    seoul_bull_workspace, tmp_path
):
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    panorama = CameraIntrinsics("EQUIRECTANGULAR", 270, 480, {})
    recon.clone_with_changes(cameras=[panorama]).save(seoul_bull_workspace)

    out = tmp_path / "out" / "panorama.png"
    result = CliRunner().invoke(
        main,
        ["epipolar", str(seoul_bull_workspace), "1", "2"]
        + ["--undistort", "--draw", str(out)],
    )
    assert result.exit_code == 1
    assert "--undistort" in result.output and "EQUIRECTANGULAR" in result.output
    assert not out.parent.exists()


def test_sweep_matches_features_where_the_pictures_show_them(kerry_park_workspace_once):
    """The matches are of features inside both pictures, and more of them
    satisfy the epipolar constraint than when the fisheye pixels are matched."""
    recon = SfmrReconstruction.load(kerry_park_workspace_once)
    recon = recon.subset_by_image_indices(np.array([3, 4], dtype=np.uint32))
    views = tuple(display._UndistortedView.from_recon(recon, i) for i in (0, 1))
    focal = min(recon.cameras[0].focal_lengths)

    def correct_and_inside(matched_views):
        sweep = display._sweep_matches(
            recon.image_intrinsics(0),
            recon.image_intrinsics(1),
            *(get_sift_path_from_recon(recon, name) for name in recon.image_names),
            display._PairPoses.from_recon(recon, 0, 1),
            sweep_max_features=800,
            sweep_window_size=30,
            max_features=None,
            views=matched_views,
        )
        rows = np.array(sweep.feature_pairs)
        pixels = [
            np.asarray(positions, dtype=np.float64)[rows[:, i]]
            for i, positions in enumerate((sweep.positions1, sweep.positions2))
        ]
        inside = np.logical_and(
            *(v.holds(v.undistort_points(at)) for v, at in zip(views, pixels))
        )
        _, off_plane = _epipolar_planes(recon, pixels)
        close = off_plane * focal < 1.0
        return np.count_nonzero(close & inside), inside

    undistorted, inside = correct_and_inside(views)
    assert inside.all()
    raw, _ = correct_and_inside(None)
    assert undistorted > 2 * raw


def test_sweep_undistort_draws_through_the_command(kerry_park_workspace, tmp_path):
    names = SfmrReconstruction.load(kerry_park_workspace).image_names[:2]
    out = tmp_path / "sweep.png"
    options = ("--sweep-with-max-features", "300", "--max-features", "20")
    output = _epipolar(kerry_park_workspace, *names, "--draw", str(out), *options)
    assert "Visualized 20 sweep matches" in output
    assert read_image_rgb(out).shape == (480, 480, 3)


def test_sweep_rectify_draws_through_the_command(seoul_bull_workspace, tmp_path):
    out = tmp_path / "sweep.png"
    options = ("--sweep-with-max-features", "300", "--max-features", "20")
    options += ("--no-lines", "--feature-size", "1", "--side-by-side")
    output = _epipolar(
        seoul_bull_workspace, "1", "2", "--draw", str(out), *options, mode="--rectify"
    )
    assert "Visualized 20 sweep matches" in output
    # Each match is marked, and most are correct and so on one row: a match that
    # the sweep accepts can be a wrong one some rows away.
    offsets = []
    for color in get_color_palette(20):
        rows = [
            np.nonzero((picture == color).all(axis=2))[0]
            for picture in np.split(read_image_rgb(out), 2, axis=1)
        ]
        if len(rows[0]) and len(rows[1]):
            offsets.append(abs(rows[0].mean() - rows[1].mean()))
    assert len(offsets) > 15
    assert np.median(offsets) <= 1


def _pinhole(focal: float) -> CameraIntrinsics:
    """A 200 x 200 pinhole camera."""
    parameters = {"focal_length_x": focal, "focal_length_y": focal}
    parameters |= {"principal_point_x": 100.0, "principal_point_y": 100.0}
    return CameraIntrinsics("PINHOLE", 200, 200, parameters)


def _draw_pair(pinholes, quaternions_wxyz, translations, points):
    """The two pictures `_draw_undistorted` makes of one feature pair on black
    images, its marker and lines in red."""
    recon = SimpleNamespace(
        quaternions_wxyz=np.array(quaternions_wxyz),
        translations=np.array(translations),
    )
    poses = display._PairPoses.from_recon(recon, 0, 1)
    images = [np.zeros((200, 200, 3), dtype=np.uint8) for _ in pinholes]
    display._draw_undistorted(
        *images, *pinholes, poses, *points, [(255, 0, 0)], 1, 1, draw_lines=True
    )
    return images


def test_a_line_passes_through_its_point_when_the_scales_differ():
    """The marker and the line are on the pixel that covers the point, also
    when one picture shows the scene at four times the scale of the other."""
    points = [np.array([[120.5, 110.5]]), np.array([[60.5, 142.5]])]
    # Image 2 is to the side of image 1, so the epipolar lines are rows.
    images = _draw_pair(
        [_pinhole(100.0), _pinhole(400.0)],
        [[1.0, 0.0, 0.0, 0.0]] * 2,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        points,
    )
    for image, point in zip(images, points):
        assert np.flatnonzero(image[:, 5, 0]).tolist() == [int(point[0, 1])]
