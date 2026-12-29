# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Stereo rectification of a pair of pinhole pictures, for drawing."""

from dataclasses import dataclass

import cv2
import numpy as np

from ..camera.cameras import get_intrinsic_matrix
from .._sfmtool.geometry import CameraIntrinsics

# A pair whose rectified pictures would show the middle of a photograph at less
# than this fraction of its size is not rectified: a corner of the photograph is
# stretched over the rest, or the other picture covers a much wider view.
_MIN_MIDDLE_SCALE = 0.1


@dataclass
class RectifiedView:
    """One picture of a rectified pair.

    `homography` takes positions in the pinhole picture to positions in the
    rectified one, which is `width` by `height`. Both are in camera coordinates,
    where the centre of pixel (0, 0) is (0.5, 0.5).
    """

    homography: np.ndarray
    width: int
    height: int

    def rectify_image(self, image: np.ndarray) -> np.ndarray:
        """The rectified picture of a pinhole picture, black outside of it."""
        # OpenCV works in column and row numbers, where the centre of pixel
        # (0, 0) is (0, 0).
        to_camera = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        homography = np.linalg.inv(to_camera) @ self.homography @ to_camera
        size = (self.width, self.height)
        return cv2.warpPerspective(image, homography, size, flags=cv2.INTER_LINEAR)

    def rectify_points(self, points: np.ndarray) -> np.ndarray:
        """Where (N, 2) points of the pinhole picture are in the rectified one."""
        return _apply(self.homography, points)


def _apply(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The (N, 2) `points` mapped by a homography."""
    mapped = np.column_stack([points, np.ones(len(points))]) @ homography.T
    return mapped[:, :2] / mapped[:, 2:]


def compute_stereo_rectification(
    pinhole1: CameraIntrinsics,
    pinhole2: CameraIntrinsics,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
) -> tuple[RectifiedView, RectifiedView] | None:
    """The rectified views of two pictures with `PINHOLE` cameras.

    ``cv2.stereoRectify`` gives the rotations. It expects OpenCV/COLMAP-frame
    (+Z-forward, Y-down) poses, so the relative pose ``(R_rel, t_rel)`` must be
    built from OpenCV-frame camera poses, not canonical (``.sfmr``) ones.
    Callers holding canonical poses S-flip them first (see
    ``colmap.convention`` and the epipolar invariant in
    ``specs/formats/sfmr-file-format.md`` § "Conversions happen at the I/O
    boundary").

    The two views share one camera, whose focal length is the longest that
    leaves both whole pictures in view. OpenCV's own projection matrices are not
    used, since for cameras that turn towards each other they can leave both
    pictures out of view.

    Returns `None` when a picture reaches 90° or more from the axis of the
    rectified view, where a pinhole camera sees nothing, or would be drawn too
    small to be of use.

    Args:
        pinhole1: Camera of picture 1
        pinhole2: Camera of picture 2
        R_rel: Relative rotation from camera 1 to camera 2 (3x3), OpenCV frame
        t_rel: Relative translation from camera 1 to camera 2 (3), OpenCV frame
    """
    pinholes = (pinhole1, pinhole2)
    size = np.array(
        [max(p.width for p in pinholes), max(p.height for p in pinholes)], dtype=int
    )
    # OpenCV 5.0 is strict about argument shapes/dtypes: the matrices must be
    # contiguous 3x3 float64 and t a 3x1 float64 column vector.
    Ks = [
        np.ascontiguousarray(get_intrinsic_matrix(p), dtype=np.float64)
        for p in pinholes
    ]
    no_distortion = np.zeros((5, 1), dtype=np.float64)
    R1_rect, R2_rect, *_ = cv2.stereoRectify(
        Ks[0],
        no_distortion,
        Ks[1],
        no_distortion,
        size.tolist(),
        np.ascontiguousarray(R_rel, dtype=np.float64).reshape(3, 3),
        np.ascontiguousarray(t_rel, dtype=np.float64).reshape(3, 1),
    )

    # From a picture to the plane at depth 1 of its rectified view.
    to_plane = [R @ np.linalg.inv(K) for R, K in zip((R1_rect, R2_rect), Ks)]
    corners = []
    for pinhole, homography in zip(pinholes, to_plane):
        w, h = pinhole.width, pinhole.height
        picture = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
        # The depth is linear over the picture, so it is positive everywhere
        # when it is at the corners.
        if (picture @ homography[2, :2] + homography[2, 2]).min() <= 0:
            return None
        corners.append(_apply(homography, picture))
    low, high = np.min(corners, axis=(0, 1)), np.max(corners, axis=(0, 1))
    focal = np.min(size / (high - low))
    cx, cy = size / 2 - focal * (low + high) / 2
    K_rect = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])

    views = []
    for pinhole, homography in zip(pinholes, to_plane):
        homography = K_rect @ homography
        middle = np.array([pinhole.width / 2, pinhole.height / 2, 1.0])
        # The Jacobian determinant of a homography is its area scale.
        area_scale = np.linalg.det(homography) / (homography[2] @ middle) ** 3
        if area_scale < _MIN_MIDDLE_SCALE**2:
            return None
        views.append(RectifiedView(homography, *size.tolist()))
    return views[0], views[1]
