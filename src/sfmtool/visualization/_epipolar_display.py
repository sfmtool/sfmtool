# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Epipolar geometry visualization for SfM reconstructions."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from ..camera.cameras import (
    EQUIRECTANGULAR,
    _refuse_panorama,
    colmap_camera_from_intrinsics,
    get_intrinsic_matrix,
)
from .._image_load import require_camera_size
from .._sfmtool.fileio import read_image_rgb, write_image_rgb
from ..sift.file import get_sift_path_from_recon
from ..fileio import SiftFile
from .._sfmtool.analysis import epipolar_curves
from .._sfmtool.flow import WarpMap
from .._sfmtool.geometry import CameraIntrinsics, RotQuaternion
from .._undistort_images import _features_in_frame
from ._common import get_color_palette
from ._rectification import compute_stereo_rectification


# Two camera centres closer than this fraction of the distance to the points the
# images see are one centre, which has no epipolar lines.
_MIN_BASELINE = 1e-9


def _covering_pixel(position: np.ndarray) -> tuple[int, int]:
    """The `(column, row)` of the pixel that covers an image position.

    Pixel (0, 0) covers [0, 1) x [0, 1), and OpenCV draws at column and row
    numbers.
    """
    return math.floor(position[0]), math.floor(position[1])


def _draw_epipolar_line(
    image: np.ndarray,
    line: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw the line `a x + b y + c = 0`, given as `(a, b, c)`, across an image."""
    h, w = image.shape[:2]
    a, b, c = line
    if a == 0 and b == 0:
        return

    # The ends are taken on the two image borders the line runs between, so for
    # a line that crosses the image neither is far outside it.
    if abs(b) >= abs(a):
        ends = [(x, -(a * x + c) / b) for x in (0, w - 1)]
        across, size = [y for _, y in ends], h
    else:
        ends = [(-(b * y + c) / a, y) for y in (0, h - 1)]
        across, size = [x for x, _ in ends], w
    # The outer halves of the border pixels are inside the image.
    if max(across) < -0.5 or min(across) > size - 0.5:
        return
    start, end = [(int(round(x)), int(round(y))) for x, y in ends]
    cv2.line(image, start, end, color, thickness)


def _curve_anchor_depths(
    recon,
    track_point_indexes: np.ndarray,
    R_from: np.ndarray,
    t_from: np.ndarray,
    R_other: np.ndarray,
    t_other: np.ndarray,
    from_panorama: bool = False,
) -> np.ndarray:
    """Per-feature seed depth for epipolar-curve sampling, in `R_from` coords.

    Uses the reconstructed track depth when a finite triangulated 3D point is
    available (and is in front of the camera); otherwise, as for a point at
    infinity, which has no depth, the baseline length
    `‖C_other − C_from‖`. A panorama (`from_panorama`) sees points on every
    side, so its depth is the distance to the point. `track_point_indexes` is
    one entry per feature pair with `-1` marking unmatched features. See
    specs/core/camera/epipolar-curves.md ("Caller-side seeding strategy") for
    the rationale.
    """
    c_from = -R_from.T @ t_from
    c_other = -R_other.T @ t_other
    baseline = float(np.linalg.norm(c_other - c_from))
    if baseline < 1e-9:
        baseline = 1.0  # degenerate; Rust returns empty anyway.

    depths = np.full(len(track_point_indexes), baseline, dtype=np.float64)
    valid = track_point_indexes >= 0
    # A point at infinity is a direction with no depth, so its feature keeps
    # the baseline seed.
    valid[valid] = ~np.asarray(recon.point_is_at_infinity)[track_point_indexes[valid]]
    if not valid.any():
        return depths
    pids = track_point_indexes[valid]
    points = np.asarray(recon.positions)[pids]
    # Canonical cameras look down -Z, so depth (positive in front) is -z, where
    # z = R_from[2, :] · X + t_from[2] is the camera-space z of the track point.
    if from_panorama:
        track_depths = np.linalg.norm(points - c_from, axis=1)
    else:
        track_depths = -(points @ R_from[2, :] + t_from[2])
    in_front = track_depths > 0
    if in_front.any():
        valid_idx = np.where(valid)[0]
        depths[valid_idx[in_front]] = track_depths[in_front]
    return depths


def _draw_polyline(
    image: np.ndarray,
    polyline: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw an epipolar curve on an image.

    The Rust sampler returns vertices that are already inside the image
    rectangle, so no clipping is needed here: each is drawn at the pixel that
    covers it.
    """
    if polyline is None or len(polyline) < 2:
        return
    pts = np.floor(np.asarray(polyline, dtype=np.float64)).astype(np.int32)
    pts = pts.reshape(-1, 1, 2)
    cv2.polylines(image, [pts], False, color, thickness)


@dataclass
class _PairPoses:
    """The two images' `cam_from_world` poses, canonical and OpenCV-frame.

    The canonical (.sfmr) poses look down -Z and drive the epipolar-curve
    renderer and the depth seeding. The OpenCV/COLMAP-frame poses are their
    S-flips (S-only; §1 invariant), for the pixel-space consumers (pycolmap's
    epipolar-guided matcher and `cv2.stereoRectify`), which expect +Z-forward
    camera frames.
    """

    quat1: np.ndarray
    t1: np.ndarray
    R1: np.ndarray
    quat2: np.ndarray
    t2: np.ndarray
    R2: np.ndarray
    q1_cv: np.ndarray
    t1_cv: np.ndarray
    R1_cv: np.ndarray
    q2_cv: np.ndarray
    t2_cv: np.ndarray
    R2_cv: np.ndarray

    @classmethod
    def from_recon(cls, recon, image1_idx: int, image2_idx: int) -> "_PairPoses":
        from ..colmap.convention import flip_camera_pose_s

        quaternions = recon.quaternions_wxyz
        translations = recon.translations
        quat1 = quaternions[image1_idx]
        quat2 = quaternions[image2_idx]
        t1 = np.asarray(translations[image1_idx], dtype=np.float64)
        t2 = np.asarray(translations[image2_idx], dtype=np.float64)
        q1_cv, t1_cv = flip_camera_pose_s(quat1, t1)
        q2_cv, t2_cv = flip_camera_pose_s(quat2, t2)
        return cls(
            quat1=quat1,
            t1=t1,
            R1=RotQuaternion.from_wxyz_array(quat1).to_rotation_matrix(),
            quat2=quat2,
            t2=t2,
            R2=RotQuaternion.from_wxyz_array(quat2).to_rotation_matrix(),
            q1_cv=q1_cv,
            t1_cv=t1_cv,
            R1_cv=RotQuaternion.from_wxyz_array(q1_cv).to_rotation_matrix(),
            q2_cv=q2_cv,
            t2_cv=t2_cv,
            R2_cv=RotQuaternion.from_wxyz_array(q2_cv).to_rotation_matrix(),
        )

    def relative_pose_cv(self) -> tuple[np.ndarray, np.ndarray]:
        """Image 2's OpenCV-frame pose relative to image 1's, as `(R, t)`."""
        R_rel = self.R2_cv @ self.R1_cv.T
        t_rel = self.t2_cv - R_rel @ self.t1_cv
        return R_rel, t_rel


def _has_baseline(recon, image1_idx: int, image2_idx: int, poses: _PairPoses) -> bool:
    """Whether two images have camera centres that are apart.

    The centres of two images taken from one place, such as tiles of a
    panorama, differ by rounding error, whose direction means nothing. A
    reconstruction can be in any unit, so the distance is compared with the
    median distance from the images to the finite points they see, and with
    the rounding error of the centres' own coordinates, which are large in a
    geographic frame. Images that see no finite point give no such distance;
    one unit stands in for it.
    """
    centres = [-poses.R1.T @ poses.t1, -poses.R2.T @ poses.t2]
    track_images = np.asarray(recon.track_image_indexes)
    track_points = np.asarray(recon.track_point_indexes)
    at_infinity = np.asarray(recon.point_is_at_infinity)
    positions = np.asarray(recon.positions)
    distances = []
    for image_idx, centre in zip((image1_idx, image2_idx), centres):
        seen = track_points[track_images == image_idx]
        seen = seen[~at_infinity[seen]]
        distances.append(np.linalg.norm(positions[seen] - centre, axis=1))
    distances = np.concatenate(distances)
    distance = np.median(distances) if len(distances) else 1.0
    rounding = 100 * np.finfo(np.float64).eps * max(map(np.linalg.norm, centres))
    baseline = np.linalg.norm(centres[1] - centres[0])
    return bool(baseline > _MIN_BASELINE * distance + rounding)


@dataclass
class _UndistortedView:
    """One image with its lens distortion removed, as `--undistort` draws it.

    `intrinsics` are the image's own, with its intrinsic adjustment applied.
    `pinhole` is the camera of the undistorted picture, made by
    `_undistorted_camera` from the camera the image shares with others.
    """

    intrinsics: CameraIntrinsics
    pinhole: CameraIntrinsics

    @classmethod
    def from_recon(cls, recon, image_idx: int) -> "_UndistortedView":
        camera = recon.cameras[recon.camera_indexes[image_idx]]
        return cls(recon.image_intrinsics(image_idx), _undistorted_camera(camera))

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """The undistorted picture of the RGB photograph `image`."""
        warp = WarpMap.from_cameras(src=self.intrinsics, dst=self.pinhole)
        return warp.remap_bilinear(image)

    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        """Where (N, 2) points of the photograph are in the undistorted picture.

        A point whose ray is 90° or more off the axis has no place there, and
        its row is NaN.
        """
        points = np.asarray(points, dtype=np.float64)
        rays = self.intrinsics.pixel_to_ray_batch(points)
        return self.pinhole.ray_to_pixel_batch(rays)

    def holds(self, undistorted_points: np.ndarray) -> np.ndarray:
        """Whether each (N, 2) point is inside the undistorted picture."""
        keep, _ = _features_in_frame(
            undistorted_points, self.pinhole.width, self.pinhole.height
        )
        return keep


def _undistorted_camera(camera: CameraIntrinsics) -> CameraIntrinsics:
    """The pinhole camera that images of `camera` are undistorted to, of its size.

    For a perspective camera it is the widest pinhole with no black border. A
    fisheye camera can see 180° or more, which no pinhole does, so there it is
    the pinhole with the camera's own focal lengths and principal point: the
    middle of the picture keeps its scale and the periphery falls outside.
    """
    if "FISHEYE" not in camera.model:
        return camera.best_fit_inside_pinhole(camera.width, camera.height)
    fx, fy = camera.focal_lengths
    cx, cy = camera.principal_point
    parameters = {
        "focal_length_x": fx,
        "focal_length_y": fy,
        "principal_point_x": cx,
        "principal_point_y": cy,
    }
    return CameraIntrinsics("PINHOLE", camera.width, camera.height, parameters)


@dataclass
class _UndistortedPair:
    """Both images and their COLMAP cameras, before and after removing lens
    distortion, as `--rectify` uses them."""

    cam1: pycolmap.Camera
    cam2: pycolmap.Camera
    bitmap1: pycolmap.Bitmap
    bitmap2: pycolmap.Bitmap
    undist_cam1: pycolmap.Camera
    undist_cam2: pycolmap.Camera

    def rgb_images(self) -> tuple[np.ndarray, np.ndarray]:
        """The undistorted images as RGB arrays of their own, ready to draw on."""
        img1 = np.array(self.bitmap1.to_array())
        img2 = np.array(self.bitmap2.to_array())
        return img1, img2


def _require_sift_path(recon, image_idx: int, image_name: str) -> Path:
    """The image's `.sift` path in the feature folder the reconstruction
    records, raising `FileNotFoundError` if it is missing."""
    sift_path = get_sift_path_from_recon(recon, recon.image_names[image_idx])
    if not sift_path.exists():
        raise FileNotFoundError(
            f"SIFT file not found for {image_name}. Expected at: {sift_path}."
        )
    return sift_path


def _read_and_undistort(
    recon, image1_idx: int, image2_idx: int, image1_path: Path, image2_path: Path
) -> _UndistortedPair:
    """Read both images, build their pycolmap cameras, and undistort them."""
    bitmap1 = pycolmap.Bitmap.read(str(image1_path), as_rgb=True)
    bitmap2 = pycolmap.Bitmap.read(str(image2_path), as_rgb=True)
    if bitmap1 is None or bitmap2 is None:
        raise ValueError("Could not read image files as Bitmaps.")

    cam1 = colmap_camera_from_intrinsics(recon.image_intrinsics(image1_idx))
    cam2 = colmap_camera_from_intrinsics(recon.image_intrinsics(image2_idx))

    options = pycolmap.UndistortCameraOptions()
    options.blank_pixels = 0
    undist_bitmap1, undist_cam1 = pycolmap.undistort_image(options, bitmap1, cam1)
    undist_bitmap2, undist_cam2 = pycolmap.undistort_image(options, bitmap2, cam2)
    return _UndistortedPair(
        cam1=cam1,
        cam2=cam2,
        bitmap1=undist_bitmap1,
        bitmap2=undist_bitmap2,
        undist_cam1=undist_cam1,
        undist_cam2=undist_cam2,
    )


def _compute_rectification(undistorted: _UndistortedPair, poses: _PairPoses):
    """The stereo rectification of an undistorted image pair."""
    R_rel, t_rel = poses.relative_pose_cv()
    return compute_stereo_rectification(
        undistorted.cam1,
        undistorted.cam2,
        undistorted.undist_cam1,
        undistorted.undist_cam2,
        R_rel,
        t_rel,
    )


def _subsample_evenly(count: int, max_count: int | None) -> np.ndarray | None:
    """Indexes of `max_count` evenly spaced items of `count`, or `None` to keep
    them all."""
    if max_count is None or count <= max_count:
        return None
    return np.linspace(0, count - 1, max_count, dtype=int)


def _shared_observations(
    recon,
    image1_idx: int,
    image2_idx: int,
    image1_name: str,
    image2_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The observations of the 3D points that both images see.

    Returns three arrays with one entry per shared point: the row of image 1's
    observation in the track arrays, the row of image 2's, and the index of the
    point. An image's first observation of a point is taken.
    """
    track_images = np.asarray(recon.track_image_indexes)
    track_points = np.asarray(recon.track_point_indexes)
    rows1 = np.flatnonzero(track_images == image1_idx)
    rows2 = np.flatnonzero(track_images == image2_idx)
    points, first1, first2 = np.intersect1d(
        track_points[rows1], track_points[rows2], return_indices=True
    )
    if len(points) == 0:
        raise ValueError(
            f"No shared features found between '{image1_name}' and '{image2_name}'"
        )
    return rows1[first1], rows2[first2], points.astype(np.int64)


def _observed_pixels(
    recon, image_idx: int, image_name: str, rows: np.ndarray
) -> np.ndarray:
    """The `(N, 2)` pixels of the observations of one image at `rows` of the
    track arrays: the keypoints of an `embedded_patches` reconstruction, which
    has no `.sift` files, and the features of a `sift_files` one."""
    if recon.feature_source == "embedded_patches":
        pixels = np.asarray(recon.keypoints_xy)[rows]
    else:
        with SiftFile(_require_sift_path(recon, image_idx, image_name)) as reader:
            positions = np.asarray(reader.read_positions())
        pixels = positions[np.asarray(recon.track_feature_indexes)[rows], :2]
    return np.ascontiguousarray(pixels, dtype=np.float64)


def _seen_in_both(
    views: tuple[_UndistortedView, _UndistortedView],
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> np.ndarray:
    """Which rows of `pts1` and `pts2`, the pixels of the shared features in the
    two photographs, lie inside both undistorted pictures, as a mask.

    Prints how many do not, and raises `ValueError` when none does.
    """
    keep = np.ones(len(pts1), dtype=bool)
    for view, pts in zip(views, (pts1, pts2)):
        keep &= view.holds(view.undistort_points(pts))
    if not keep.any():
        raise ValueError(
            f"None of the {len(keep)} shared features lies inside both "
            "undistorted pictures. Draw the pair without --undistort."
        )
    if not keep.all():
        print(
            f"Leaving out {np.count_nonzero(~keep)} of {len(keep)} shared "
            "features, which lie outside an undistorted picture"
        )
    return keep


@dataclass
class _SweepResult:
    """Sort-and-sweep matches between the two images.

    `rectification_safe` is false when the epipole lies in the frame, in which
    case the matcher swept in polar coordinates and no rectified view exists.
    """

    feature_pairs: list[tuple[int, int]]
    positions1: np.ndarray
    positions2: np.ndarray
    rectification_safe: bool


def _sweep_matches(
    cam1: CameraIntrinsics,
    cam2: CameraIntrinsics,
    sift1_path: Path,
    sift2_path: Path,
    poses: _PairPoses,
    sweep_max_features: int,
    sweep_window_size: int,
    max_features: int | None,
    views: tuple[_UndistortedView, _UndistortedView] | None,
) -> _SweepResult:
    """Match the first `sweep_max_features` features of each image by sort-and-sweep.

    With `views`, the features inside the undistorted pictures are matched, at
    their places there. The positions returned are in the photographs.
    """
    with SiftFile(sift1_path) as reader:
        positions1 = reader.read_positions(count=sweep_max_features)
        descriptors1 = reader.read_descriptors(count=sweep_max_features)

    with SiftFile(sift2_path) as reader:
        positions2 = reader.read_positions(count=sweep_max_features)
        descriptors2 = reader.read_descriptors(count=sweep_max_features)

    match_positions1, match_positions2 = positions1, positions2
    if views is not None:
        cam1, cam2 = views[0].pinhole, views[1].pinhole
        match_positions1 = views[0].undistort_points(positions1)
        match_positions2 = views[1].undistort_points(positions2)
        kept1 = np.flatnonzero(views[0].holds(match_positions1))
        kept2 = np.flatnonzero(views[1].holds(match_positions2))
        match_positions1, descriptors1 = match_positions1[kept1], descriptors1[kept1]
        match_positions2, descriptors2 = match_positions2[kept2], descriptors2[kept2]

    from ..feature_match._geometry import check_rectification_safe

    rectification_safe = check_rectification_safe(
        get_intrinsic_matrix(cam1),
        poses.R1,
        poses.t1,
        get_intrinsic_matrix(cam2),
        poses.R2,
        poses.t2,
        width=cam1.width,
        height=cam1.height,
        margin=50,
    )

    # pycolmap poses in the OpenCV frame for the epipolar-guided matcher.
    pose1 = pycolmap.Rigid3d(pycolmap.Rotation3d(np.roll(poses.q1_cv, -1)), poses.t1_cv)
    pose2 = pycolmap.Rigid3d(pycolmap.Rotation3d(np.roll(poses.q2_cv, -1)), poses.t2_cv)

    from ..feature_match import match_image_pair

    mutual_matches = match_image_pair(
        pose1,
        pose2,
        cam1,
        cam2,
        match_positions1,
        descriptors1,
        match_positions2,
        descriptors2,
        window_size=sweep_window_size,
    )

    if rectification_safe:
        match_method = "rectified sweep"
    else:
        match_method = "polar sweep (in-frame epipole)"

    if not mutual_matches:
        raise ValueError(f"No mutual matches found using {match_method}.")

    indices = _subsample_evenly(len(mutual_matches), max_features)
    if indices is not None:
        mutual_matches = [mutual_matches[i] for i in indices]

    feature_pairs = [(m[0], m[1]) for m in mutual_matches]
    if views is not None:
        feature_pairs = [(kept1[i], kept2[j]) for i, j in feature_pairs]

    print(f"Found {len(feature_pairs)} matches using {match_method}")
    return _SweepResult(
        feature_pairs=feature_pairs,
        positions1=positions1,
        positions2=positions2,
        rectification_safe=rectification_safe,
    )


def _draw_rectified(
    img1: np.ndarray,
    img2: np.ndarray,
    rect_pts1: np.ndarray,
    rect_pts2: np.ndarray,
    colors: list[tuple[int, int, int]],
    feature_size: int,
    draw_lines: bool,
) -> None:
    """Draw features on a rectified pair, with a shared scanline per pair.

    In a rectified pair the epipolar lines are image rows, so each pair's line
    is the row halfway between its two features' rows.
    """
    for i in range(len(rect_pts1)):
        color = colors[i]
        p1 = rect_pts1[i]
        p2 = rect_pts2[i]

        cv2.circle(img1, _covering_pixel(p1), feature_size, color, -1)
        cv2.circle(img2, _covering_pixel(p2), feature_size, color, -1)

        if draw_lines:
            y = math.floor((p1[1] + p2[1]) / 2)
            cv2.line(img1, (0, y), (img1.shape[1], y), color, 1)
            cv2.line(img2, (0, y), (img2.shape[1], y), color, 1)


def _draw_undistorted(
    img1: np.ndarray,
    img2: np.ndarray,
    pinhole1: CameraIntrinsics,
    pinhole2: CameraIntrinsics,
    poses: _PairPoses,
    pts1: np.ndarray,
    pts2: np.ndarray,
    colors: list[tuple[int, int, int]],
    feature_size: int,
    line_thickness: int,
    draw_lines: bool,
) -> None:
    """Draw features and straight epipolar lines on an undistorted pair.

    `pts1` and `pts2` are feature positions in the undistorted images, whose
    cameras are `pinhole1` and `pinhole2`. The caller sets `draw_lines` only for
    a pair that `_has_baseline`, since any other has no epipolar lines.
    """
    from ..feature_match._geometry import get_fundamental_matrix

    F_undist = get_fundamental_matrix(
        get_intrinsic_matrix(pinhole1),
        poses.R1,
        poses.t1,
        get_intrinsic_matrix(pinhole2),
        poses.R2,
        poses.t2,
    )

    # Pixel (0, 0) covers [0, 1) x [0, 1) in the cameras' coordinates and is
    # drawn at (0, 0), so a drawing position is a camera position less 0.5.
    from_drawing = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    F_undist = from_drawing.T @ F_undist @ from_drawing
    pts1 = pts1 - 0.5
    pts2 = pts2 - 0.5

    for i in range(len(pts1)):
        color = colors[i]
        pos1 = pts1[i]
        pos2 = pts2[i]

        pt1 = (int(round(pos1[0])), int(round(pos1[1])))
        cv2.circle(img1, pt1, feature_size, color, -1)

        if draw_lines:
            p1_homog = np.array([pos1[0], pos1[1], 1.0])
            epipolar_line2 = F_undist @ p1_homog
            _draw_epipolar_line(img2, epipolar_line2, color, line_thickness)

        pt2 = (int(round(pos2[0])), int(round(pos2[1])))
        cv2.circle(img2, pt2, feature_size, color, -1)

        if draw_lines:
            p2_homog = np.array([pos2[0], pos2[1], 1.0])
            epipolar_line1 = F_undist.T @ p2_homog
            _draw_epipolar_line(img1, epipolar_line1, color, line_thickness)


def _draw_on_original(
    img1: np.ndarray,
    img2: np.ndarray,
    recon,
    cam1_intrinsics,
    cam2_intrinsics,
    poses: _PairPoses,
    pts1: np.ndarray,
    pts2: np.ndarray,
    track_point_indexes: np.ndarray,
    colors: list[tuple[int, int, int]],
    feature_size: int,
    line_thickness: int,
    draw_lines: bool,
) -> None:
    """Draw features and epipolar curves on the original (distorted) images.

    The epipolar geometry goes through the full camera model, so the "lines"
    are curves for fisheye and wide-FOV cameras. See
    specs/core/camera/epipolar-curves.md.
    """
    if draw_lines:
        R1, t1, quat1 = poses.R1, poses.t1, poses.quat1
        R2, t2, quat2 = poses.R2, poses.t2, poses.quat2
        anchors_from_cam1 = _curve_anchor_depths(
            recon,
            track_point_indexes,
            R1,
            t1,
            R2,
            t2,
            from_panorama=cam1_intrinsics.model == EQUIRECTANGULAR,
        )
        anchors_from_cam2 = _curve_anchor_depths(
            recon,
            track_point_indexes,
            R2,
            t2,
            R1,
            t1,
            from_panorama=cam2_intrinsics.model == EQUIRECTANGULAR,
        )
        curves_in_2 = epipolar_curves(
            pts1,
            anchors_from_cam1,
            cam1_intrinsics,
            quat1,
            t1,
            cam2_intrinsics,
            quat2,
            t2,
        )
        curves_in_1 = epipolar_curves(
            pts2,
            anchors_from_cam2,
            cam2_intrinsics,
            quat2,
            t2,
            cam1_intrinsics,
            quat1,
            t1,
        )

    for i, color in enumerate(colors):
        p1 = pts1[i]
        p2 = pts2[i]
        cv2.circle(img1, _covering_pixel(p1), feature_size, color, -1)
        cv2.circle(img2, _covering_pixel(p2), feature_size, color, -1)

        if draw_lines:
            _draw_polyline(img2, curves_in_2[i], color, line_thickness)
            _draw_polyline(img1, curves_in_1[i], color, line_thickness)


def _other_output_path(output_path: Path) -> Path:
    """Where the second image goes when both are saved to separate files."""
    return output_path.with_name(f"{output_path.stem}_other{output_path.suffix}")


def _save_output(
    img1: np.ndarray,
    img2: np.ndarray,
    output_path: Path,
    side_by_side: bool,
    save_which: str,
) -> None:
    """Write the drawn images as one side-by-side image or as separate files."""
    output_path.parent.mkdir(exist_ok=True, parents=True)

    if side_by_side:
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        max_height = max(h1, h2)

        output = np.zeros((max_height, w1 + w2, 3), dtype=np.uint8)
        output[:h1, :w1] = img1
        output[:h2, w1 : w1 + w2] = img2

        write_image_rgb(output_path, output)
        print(f"Visualized pairs to: {output_path} (side-by-side)")
    elif save_which == "both":
        output_path_other = _other_output_path(output_path)

        write_image_rgb(output_path, img1)
        write_image_rgb(output_path_other, img2)
        print(f"Visualized pairs to: {output_path} and {output_path_other}")
    elif save_which == "first":
        write_image_rgb(output_path, img1)
        print(f"Visualized pairs to: {output_path}")
    elif save_which == "second":
        write_image_rgb(output_path, img2)
        print(f"Visualized pairs to: {output_path}")
    else:
        raise ValueError(
            f"Invalid save_which value: {save_which}. Must be 'both', 'first', or 'second'."
        )


def draw_epipolar_visualization(
    recon,
    image1_name: str,
    image2_name: str,
    output_path: str | Path,
    max_features: int | None = None,
    line_thickness: int = 1,
    feature_size: int = 3,
    rectify: bool = False,
    undistort: bool = False,
    draw_lines: bool = True,
    side_by_side: bool = False,
    sweep_max_features: int | None = None,
    sweep_window_size: int = 30,
    save_which: str = "both",
) -> None:
    """Create a visualization of features and epipolar lines between two images.

    The feature pairs come from the reconstruction's shared tracks, or from
    sort-and-sweep matching when `sweep_max_features` is set. They are drawn
    on rectified images (`rectify`), on undistorted images (`undistort`), or
    on the original images with epipolar curves through the full camera model.

    Raises `ValueError`, before anything is written, for a pair that cannot be
    drawn: one with no shared track, one with a photograph that is not its
    camera's size, or, with `rectify`, one whose images have the same camera
    centre.

    A file at `output_path` is replaced. When the second image goes to a file
    of its own, named with `_other`, and that file exists, this raises
    `ValueError` before anything is written, since the caller did not name it.

    Args:
        recon: SfmrReconstruction containing camera parameters, poses, and tracks
        image1_name: Whole image name of the first image, as in `image_names`
        image2_name: Whole image name of the second image
        output_path: Path where visualization should be saved
        max_features: Maximum number of shared features to visualize (default: all)
        line_thickness: Thickness of epipolar lines in pixels
        feature_size: Size of feature point markers in pixels
        rectify: Whether to rectify images
        undistort: Whether to remove lens distortion. Features outside either
            undistorted image are left out
        side_by_side: Whether to combine images side-by-side or save separately
        sweep_max_features: If set, runs sort-and-sweep matching with this many
            features of each image's `.sift` file, so only for a `sift_files`
            reconstruction
        sweep_window_size: Window size for sort-and-sweep matching
        save_which: Which image(s) to save - "both", "first", or "second"
    """
    workspace_dir = Path(recon.workspace_dir)
    output_path = Path(output_path)
    if save_which == "both" and not side_by_side:
        other_path = _other_output_path(output_path)
        if os.path.lexists(other_path):
            raise ValueError(
                f"{other_path}, where the second image goes, already exists. "
                "Nothing was written. Give another output path, save the two "
                "images side by side in one file, or, if that file is the output "
                "of an earlier run, delete it first."
            )
    image_names = recon.image_names

    for name in (image1_name, image2_name):
        if name not in image_names:
            raise ValueError(f"'{name}' is not an image name of the reconstruction")
    image1_idx = image_names.index(image1_name)
    image2_idx = image_names.index(image2_name)
    if image1_idx == image2_idx:
        raise ValueError("Cannot visualize epipolar geometry with the same image")

    cam1_intrinsics = recon.image_intrinsics(image1_idx)
    cam2_intrinsics = recon.image_intrinsics(image2_idx)

    if rectify or undistort or sweep_max_features is not None:
        for intrinsics in (cam1_intrinsics, cam2_intrinsics):
            _refuse_panorama(
                intrinsics.model,
                "--rectify, --undistort and sort-and-sweep matching need lens images,",
            )
    if rectify and (
        "FISHEYE" in cam1_intrinsics.model or "FISHEYE" in cam2_intrinsics.model
    ):
        raise ValueError(
            "--rectify is not supported for fisheye cameras (no global rectifying "
            "homography exists). Use the default visualization (epipolar curves on "
            "the original images) or --undistort."
        )

    poses = _PairPoses.from_recon(recon, image1_idx, image2_idx)

    image1_path = workspace_dir / image_names[image1_idx]
    image2_path = workspace_dir / image_names[image2_idx]
    try:
        require_camera_size(image1_path, image1_name, cam1_intrinsics)
        require_camera_size(image2_path, image2_name, cam2_intrinsics)
    except OSError as e:
        raise ValueError(f"Failed to load image files: {e}") from e

    has_baseline = _has_baseline(recon, image1_idx, image2_idx, poses)
    if rectify and not has_baseline:
        raise ValueError(
            f"--rectify cannot draw '{image1_name}' and '{image2_name}': they have "
            "the same camera centre, so there is no baseline to rectify by. Use "
            "the default visualization or --undistort."
        )

    views = None
    if undistort:
        views = (
            _UndistortedView.from_recon(recon, image1_idx),
            _UndistortedView.from_recon(recon, image2_idx),
        )

    sweep = None
    if sweep_max_features is not None:
        sweep = _sweep_matches(
            cam1_intrinsics,
            cam2_intrinsics,
            _require_sift_path(recon, image1_idx, image1_name),
            _require_sift_path(recon, image2_idx, image2_name),
            poses,
            sweep_max_features,
            sweep_window_size,
            max_features,
            views,
        )
        features1, features2 = np.asarray(sweep.feature_pairs).T
        pts1 = np.asarray(sweep.positions1, dtype=np.float64)[features1]
        pts2 = np.asarray(sweep.positions2, dtype=np.float64)[features2]
        # Sweep matches aren't tied to triangulated 3D points, so per-feature
        # track depth is unavailable; -1 sentinel routes the caller to the
        # baseline-length fallback.
        track_point_indexes = np.full(len(pts1), -1, dtype=np.int64)
    else:
        rows1, rows2, track_point_indexes = _shared_observations(
            recon, image1_idx, image2_idx, image1_name, image2_name
        )
        pts1 = _observed_pixels(recon, image1_idx, image1_name, rows1)
        pts2 = _observed_pixels(recon, image2_idx, image2_name, rows2)
        if views is not None:
            keep = _seen_in_both(views, pts1, pts2)
            pts1, pts2 = pts1[keep], pts2[keep]
            track_point_indexes = track_point_indexes[keep]
        indices = _subsample_evenly(len(pts1), max_features)
        if indices is not None:
            pts1, pts2 = pts1[indices], pts2[indices]
            track_point_indexes = track_point_indexes[indices]

    colors = get_color_palette(len(pts1))

    if rectify and sweep is not None and not sweep.rectification_safe:
        print(
            "Warning: Rectified visualization not available for in-frame epipole cases."
        )
        print("         Falling back to standard epipolar visualization.")
        rectify = False

    if rectify:
        undistorted = _read_and_undistort(
            recon, image1_idx, image2_idx, image1_path, image2_path
        )
        rectification = _compute_rectification(undistorted, poses)
        rect_pts1 = rectification.rectify_points_1(pts1)
        rect_pts2 = rectification.rectify_points_2(pts2)
        img1, img2 = undistorted.rgb_images()
        img1 = rectification.rectify_image_1(img1)
        img2 = rectification.rectify_image_2(img2)
        _draw_rectified(
            img1, img2, rect_pts1, rect_pts2, colors, feature_size, draw_lines
        )
    else:
        try:
            img1 = read_image_rgb(image1_path)
            img2 = read_image_rgb(image2_path)
        except OSError as e:
            raise ValueError(f"Failed to load image files: {e}") from e

    if views is not None:
        view1, view2 = views
        img1 = view1.undistort_image(img1)
        img2 = view2.undistort_image(img2)
        _draw_undistorted(
            img1,
            img2,
            view1.pinhole,
            view2.pinhole,
            poses,
            view1.undistort_points(pts1),
            view2.undistort_points(pts2),
            colors,
            feature_size,
            line_thickness,
            draw_lines and has_baseline,
        )
    elif not rectify:
        _draw_on_original(
            img1,
            img2,
            recon,
            cam1_intrinsics,
            cam2_intrinsics,
            poses,
            pts1,
            pts2,
            track_point_indexes,
            colors,
            feature_size,
            line_thickness,
            draw_lines,
        )

    _save_output(img1, img2, output_path, side_by_side, save_which)

    if sweep is not None:
        print(f"Visualized {len(pts1)} sweep matches")
    else:
        print(f"Visualized {len(pts1)} shared features")
    print(f"  Image 1: {image1_name}")
    print(f"  Image 2: {image2_name}")
