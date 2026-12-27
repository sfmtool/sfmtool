# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the visualization modules."""

import colorsys
import random

import numpy as np


def covering_pixels(positions: np.ndarray) -> np.ndarray:
    """The ``(N, 2)`` int32 ``(column, row)`` of the pixels that cover ``(N, 2)``
    image positions.

    Pixel (0, 0) covers [0, 1) x [0, 1), and OpenCV draws at column and row
    numbers, so a drawing calls this for each position it marks.
    """
    return np.floor(np.asarray(positions, dtype=np.float64)).astype(np.int32)


def covering_pixel(position: np.ndarray) -> tuple[int, int]:
    """:func:`covering_pixels` for one position, as OpenCV takes a centre."""
    [[column, row]] = covering_pixels([position]).tolist()
    return column, row


def get_color_palette(n_colors: int) -> list[tuple[int, int, int]]:
    """Generate a cycling color palette with distinct colors randomized.

    Returns a list of (R, G, B) tuples, for drawing with cv2 on an RGB image.
    ``n_colors <= 0`` returns an empty list.
    """
    if n_colors <= 0:
        return []
    colors = []
    for i in range(n_colors):
        hue = i / n_colors
        r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 0.9)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    random.Random(42).shuffle(colors)
    return colors
