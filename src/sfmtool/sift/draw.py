# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw SIFT feature geometry on images."""

from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def draw_sift_features(
    image_path: str | Path,
    output_path: str | Path,
    max_features: int | None = None,
    feature_indices: "np.ndarray | None" = None,
    feature_tool: str | None = None,
    feature_options: dict | None = None,
    *,
    ignore_workspace: bool = False,
    sift_path: str | Path | None = None,
) -> None:
    """Draw SIFT features with affine shape ellipses on an image.

    The centre and the ellipse are drawn at the pixels that cover them: pixel
    (0, 0) covers [0, 1) x [0, 1).

    Args:
        image_path: Path to the input image file
        output_path: Path where the output image should be saved
        max_features: Optional limit on number of features to draw (draws largest first)
        feature_indices: Optional array of feature indices to draw.
        feature_tool: Feature extraction tool name
        feature_options: Optional dict with feature tool options.
        ignore_workspace: Find the ``.sift`` file from ``feature_tool`` and
            ``feature_options`` even inside a workspace, rather than from the
            workspace's feature directory.
        sift_path: The ``.sift`` file to draw, in place of the one the three
            options above find.

    Raises:
        FileNotFoundError: If image or SIFT file doesn't exist
    """
    import cv2

    from ..fileio import SiftFile, read_image_rgb, write_image_rgb
    from ..visualization._common import covering_pixel, covering_pixels
    from .file import get_sift_path_for_image

    image_path = Path(image_path)
    output_path = Path(output_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        image = read_image_rgb(image_path)
    except OSError as e:
        raise ValueError(f"Failed to load image: {image_path}") from e

    if sift_path is None:
        sift_path = get_sift_path_for_image(
            image_path,
            feature_tool=feature_tool,
            feature_options=feature_options,
            ignore_workspace=ignore_workspace,
        )
    try:
        with SiftFile(sift_path) as reader:
            positions, affine_shapes = reader.read_positions_and_shapes(
                count=max_features
            )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"SIFT file not found for image {image_path}. "
            f"Expected at: {sift_path}. "
            f"Run 'sfm sift --extract' first to generate SIFT features."
        )

    if feature_indices is not None:
        positions = positions[feature_indices]
        affine_shapes = affine_shapes[feature_indices]

    for pos, affine_matrix in zip(positions, affine_shapes):
        # The affine applied to the unit circle, drawn as it is. Axis lengths
        # plus one angle would misplace the major axis of a sheared or
        # anisotropic shape: it lies along the left singular vector, which is
        # the first column's direction only for a similarity.
        t = np.linspace(0.0, 2.0 * np.pi, 65)
        circle = np.stack([np.cos(t), np.sin(t)])
        ring = np.asarray(affine_matrix, dtype=float) @ circle
        pts = covering_pixels(ring.T + pos).reshape(-1, 1, 2)
        # OpenCV draws a colour tuple in the image's channel order, here RGB.
        cv2.polylines(image, [pts], True, (0, 255, 0), 1)  # green
        cv2.circle(image, covering_pixel(pos), 2, (255, 0, 0), -1)  # red centre

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_image_rgb(output_path, image)
    print(f"Drew {len(positions)} features on {image_path.name}")
    print(f"  Saved to: {output_path}")
