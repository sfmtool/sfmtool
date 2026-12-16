# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Camera viewing directions and the depth-statistics check of the image pair
graph. The pairs themselves are `sfmtool.analysis.build_covisibility_pairs` and
`build_frustum_intersection_pairs`.

See ``specs/core/analysis/image-pair-graph.md``.
"""

import numpy as np

from ._sfmtool.geometry import RotQuaternion


def compute_camera_directions(quaternions: np.ndarray) -> np.ndarray:
    """Compute camera viewing directions from quaternions.

    Args:
        quaternions: (N, 4) array of quaternions in WXYZ format

    Returns:
        (N, 3) array of normalized camera viewing directions in world space
    """
    num_images = len(quaternions)
    directions = np.zeros((num_images, 3), dtype=np.float64)

    for img_idx in range(num_images):
        quat = RotQuaternion.from_wxyz_array(quaternions[img_idx])
        R_cam_from_world = quat.to_rotation_matrix()
        R_world_from_cam = R_cam_from_world.T
        # Canonical cameras look down -Z in camera space, so the world-space
        # forward (look) direction is R_world_from_cam @ (0, 0, -1) =
        # -R_world_from_cam[:, 2]. (Under the old COLMAP +Z-forward convention
        # this expression was the *negated* view direction; it self-cancelled in
        # the pairwise angle comparisons downstream, and is now genuinely the
        # forward direction — see area A.6.)
        direction = -R_world_from_cam[:, 2]
        directions[img_idx] = direction / np.linalg.norm(direction)

    return directions


def _has_valid_depth_statistics(depth_stats: dict) -> bool:
    """Check if depth statistics contain valid per-image data."""
    images = depth_stats.get("images", [])
    return any(img.get("histogram_min_z") is not None for img in images)
