# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers that read image files.

Lives at the package root so that `feature_match/`, `motion/` and
`visualization/` — which each need the same grayscale decode for optical flow —
can reach it without importing across a sibling subpackage's private surface.
"""

from pathlib import Path

import numpy as np

from .fileio import image_dimensions, read_image_rgb
from .flow import matcher_image_to_gray
from .geometry import CameraIntrinsics
from .sift import gray_from_rgb

# The grey the optical flow kernels read, defined in sfmtool-core beside the
# flow code: BT.601 luma rounded to 8 bits.
_FLOW_IMAGE_TO_GRAY = matcher_image_to_gray()


def flow_gray(rgb: np.ndarray) -> np.ndarray:
    """An ``(H, W, 3)`` uint8 RGB image as the ``(H, W)`` uint8 grey image
    the optical flow kernels read: BT.601 luma rounded to 8 bits, through
    ``sfmtool.sift.gray_from_rgb``."""
    levels = gray_from_rgb(rgb, _FLOW_IMAGE_TO_GRAY) * np.float32(255)
    return np.rint(levels).astype(np.uint8)


def load_gray(path: Path) -> np.ndarray:
    """Load an image as the grayscale uint8 image of ``flow_gray``.

    Decoded by ``read_image_rgb``, the Rust decoder, with the EXIF orientation
    ignored.
    """
    return flow_gray(read_image_rgb(path))


def require_camera_size(path: Path, image_name: str, camera: CameraIntrinsics) -> None:
    """Raise ``ValueError``, giving both sizes, when the photograph at ``path``
    is not the size of its ``camera``.

    Only the header is read. ``sfmtool-core`` makes this check itself for a
    reconstruction that ``ImagePyramidSet.read`` reads; this one is for a
    caller that reads single photographs with ``read_image_rgb``. A file that
    cannot be read raises the ``OSError`` of ``image_dimensions``.
    """
    width, height = image_dimensions(path)
    if (width, height) != (camera.width, camera.height):
        raise ValueError(
            f"image {image_name} is {width}x{height} but its camera is "
            f"{camera.width}x{camera.height}"
        )
