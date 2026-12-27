# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""
Optical flow visualization for image pairs.

This module provides functionality to visualize dense optical flow between
two images, optionally comparing flow-based keypoint advection against
correspondences from an SfM reconstruction.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .._sfmtool.spatial import KdTree2d
from .._sfmtool.flow import (
    advect_points as _rust_advect_points,
    compute_optical_flow as _rust_compute_optical_flow,
)
from .._sfmtool.fileio import read_image_rgb, write_image_rgb
from .._histogram_utils import print_histogram
from .._image_load import flow_gray
from .._workspace import (
    image_names_like,
    load_workspace_config,
    require_version_2_workspace,
)
from ..sift.file import get_sift_path_from_recon, sift_file_has_content
from ..fileio import SiftFile
from ..workspace import find_workspace_for_path
from ._common import get_color_palette

if TYPE_CHECKING:
    from .._sfmtool.reconstruction import SfmrReconstruction


def _find_nearest_within_tolerance(
    query_points: np.ndarray,
    target_points: np.ndarray,
    tolerance: float,
) -> dict[int, tuple[int, float]]:
    """Find nearest target point for each query point within tolerance.

    Returns dict mapping query_idx -> (target_idx, distance) for points
    within tolerance. Uses a KD-tree for efficient nearest-neighbor search.
    """
    if len(query_points) == 0 or len(target_points) == 0:
        return {}

    tree = KdTree2d(np.asarray(target_points, dtype=np.float32))
    query_f32 = np.asarray(query_points, dtype=np.float32)
    nearest_idx = tree.nearest(query_f32)

    nearest_pos = target_points[nearest_idx]
    diffs = query_f32 - nearest_pos
    distances = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)

    result: dict[int, tuple[int, float]] = {}
    for qi in np.where(distances <= tolerance)[0]:
        result[int(qi)] = (int(nearest_idx[qi]), float(distances[qi]))

    return result


def _flow_to_color(flow_u: np.ndarray, flow_v: np.ndarray) -> np.ndarray:
    """Convert optical flow to color on an HSV hue wheel.

    Direction maps to hue, magnitude maps to saturation. Zero flow is white,
    strong flow is vivid color. Value is always full brightness, so small
    motions show as pastel tints rather than vanishing into black.

    Returns an RGB image (uint8).
    """
    mag = np.sqrt(flow_u**2 + flow_v**2)
    angle = np.arctan2(flow_v, flow_u)

    # Normalize magnitude for visualization (99th percentile avoids outlier blowout)
    max_mag = np.percentile(mag, 99) if mag.max() > 0 else 1.0
    mag_norm = np.clip(mag / max_mag, 0, 1)

    hsv = np.zeros((*flow_u.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = ((angle + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    hsv[:, :, 1] = (mag_norm * 255).astype(np.uint8)  # Saturation = magnitude
    hsv[:, :, 2] = 255  # Value = full brightness

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _absolute_forms(path: str | Path) -> list[Path]:
    """`path` made absolute as typed, then with its links followed.

    The form as typed is left out where it is not the same file: a `..` after a
    link leads up from the link's target on Linux and macOS, and making the path
    absolute removes it with the link before it.
    """
    typed, followed = Path(os.path.abspath(path)), Path(os.path.realpath(path))
    return [typed, followed] if _is_same(typed, path) else [followed]


def _is_same(a: str | Path, b: str | Path) -> bool:
    """Whether both paths exist and lead to one file or directory."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _resolve_recon_image_index(
    image_names: list[str], workspace_dir: str | Path, image_path: Path
) -> int:
    """Index of the reconstruction image that is the file `image_path`.

    The image is looked up by its path below the reconstruction's workspace,
    however the path leads there, so `fisheye_left/frame_01.jpg` never resolves
    to `fisheye_right/frame_01.jpg`. Raises `ValueError` when the file is
    outside the workspace or is no image of the reconstruction.
    """
    in_workspace = False
    for path in _absolute_forms(image_path):
        for directory in reversed(path.parents):
            if not _is_same(directory, workspace_dir):
                continue
            in_workspace = True
            name = path.relative_to(directory).as_posix()
            names = image_names_like(name, image_names)
            if len(names) > 1:
                raise ValueError(
                    f"Image '{image_path}' matches {len(names)} reconstruction "
                    f"images that differ only in letter case ({', '.join(names)}); "
                    "spell it as one of them"
                )
            if names:
                return image_names.index(names[0])
    if in_workspace:
        raise ValueError(
            f"Image '{image_path}' is in the reconstruction's workspace "
            f"({workspace_dir}) but not in the reconstruction"
        )
    raise ValueError(
        f"Image '{image_path}' is outside the reconstruction's workspace "
        f"({workspace_dir}). With --reconstruction, both images must be "
        "image files in that workspace"
    )


def _sift_paths_in_workspace(image_paths: list[Path]) -> list[Path]:
    """The `.sift` file of each image, by the settings of the one workspace
    that holds them all.

    An image belongs to the workspace found above its path as typed, and where
    there is none, to the one above it with its links followed. Raises
    `ValueError` when an image is in no workspace or the images are in different
    ones.
    """
    advice = (
        "sfm flow needs both images in one workspace: put them below one "
        "directory, make it a workspace with 'sfm ws init', and extract their "
        "features with 'sfm sift --extract'"
    )
    paths, workspaces = [], []
    for image_path in image_paths:
        for path in _absolute_forms(image_path):
            workspace = find_workspace_for_path(path)
            if workspace is not None:
                break
        else:
            raise ValueError(f"Image '{image_path}' is in no workspace. {advice}")
        paths.append(path)
        workspaces.append(workspace)
    if not all(_is_same(workspaces[0], w) for w in workspaces[1:]):
        listed = " and ".join(
            f"image '{p}' is in the workspace {w}"
            for p, w in zip(image_paths, workspaces)
        )
        raise ValueError(f"The images are in different workspaces: {listed}. {advice}")
    prefix = load_workspace_config(workspaces[0])["feature_prefix_dir"]
    return [p.parent / prefix / f"{p.name}.sift" for p in paths]


def _get_shared_feature_pairs(
    recon: "SfmrReconstruction",
    image1_idx: int,
    image2_idx: int,
) -> list[tuple[int, int]]:
    """Extract shared feature pairs between two images from reconstruction tracks.

    Returns a list of (feat1_idx, feat2_idx) pairs, one per 3D point observed
    in both images.
    """
    image_indexes = recon.track_image_indexes
    feature_indexes = recon.track_feature_indexes
    point_ids = recon.track_point_indexes

    observations = np.column_stack([image_indexes, feature_indexes])

    obs1_mask = observations[:, 0] == image1_idx
    obs2_mask = observations[:, 0] == image2_idx

    obs1 = observations[obs1_mask]
    obs2 = observations[obs2_mask]
    point_ids1 = point_ids[obs1_mask]
    point_ids2 = point_ids[obs2_mask]

    shared_point_ids = np.intersect1d(point_ids1, point_ids2)

    feature_pairs = []
    for point_id in shared_point_ids:
        feat1_idx = obs1[point_ids1 == point_id, 1][0]
        feat2_idx = obs2[point_ids2 == point_id, 1][0]
        feature_pairs.append((int(feat1_idx), int(feat2_idx)))

    return feature_pairs


def flow_image_paths(output_path: Path, side_by_side: bool) -> list[Path]:
    """The images `draw_flow_visualization` writes for `output_path`: the flow
    field, then the annotated pair as `output_path` itself with `side_by_side`,
    and as one file for each image without it."""

    def beside(suffix: str) -> Path:
        return output_path.parent / f"{output_path.stem}_{suffix}{output_path.suffix}"

    if side_by_side:
        return [beside("flow"), output_path]
    return [beside("flow"), beside("A"), beside("B")]


def draw_flow_visualization(
    image1_path: str | Path,
    image2_path: str | Path,
    output_path: str | Path | None = None,
    preset: str = "default",
    feature_size: int = 4,
    line_thickness: int = 1,
    max_features: int | None = None,
    side_by_side: bool = False,
    recon: "SfmrReconstruction | None" = None,
    advection_tolerance: float = 3.0,
    descriptor_threshold: float = 100.0,
) -> None:
    """Visualize optical flow between two images.

    Without a reconstruction (recon=None):
        Draws only the advection hits (image1 keypoints whose advected
        position lands within tolerance of an image2 keypoint), each in its
        own palette colour. A side-by-side or separate output is produced.

    With a reconstruction (recon provided):
        Compares flow advection against reconstruction correspondences:
        - GREEN arrows: flow advection agrees with sfmr correspondence
          (advected position lands within tolerance of the matched keypoint)
        - RED arrows: sfmr correspondences that flow does NOT explain
          (advected position is far from the matched keypoint)
        - YELLOW dots: flow advection hits (keypoints that land near a
          keypoint in image2) that are NOT sfmr correspondences

    Both images must be in one workspace: `recon`'s when it is given, whose
    recorded features are read, and otherwise any one, whose settings name the
    `.sift` files. Raises `ValueError` for images that are not, before a
    photograph is read.
    """
    image1_path = Path(image1_path)
    image2_path = Path(image2_path)
    if output_path is not None:
        output_path = Path(output_path)

    # Every check of where the images and their .sift files are comes before a
    # photograph is read.
    if recon is not None:
        image_names = list(recon.image_names)
        image1_idx, image2_idx = (
            _resolve_recon_image_index(image_names, recon.workspace_dir, path)
            for path in (image1_path, image2_path)
        )
        # The tracks index the features the reconstruction was built from,
        # which are not those of the workspace nearest an image when that one
        # is nested in the reconstruction's.
        require_version_2_workspace(recon.workspace_dir)
        sift1_path, sift2_path = (
            get_sift_path_from_recon(recon, image_names[i])
            for i in (image1_idx, image2_idx)
        )
    else:
        sift1_path, sift2_path = _sift_paths_in_workspace([image1_path, image2_path])
    for sift_path in (sift1_path, sift2_path):
        if not sift_path.exists():
            raise FileNotFoundError(f"SIFT file not found: {sift_path}")

    # Only a sift_files reconstruction records the hashes.
    if recon is not None and recon.sift_content_hashes is not None:
        hashes = recon.sift_content_hashes
        for i, sift_path in ((image1_idx, sift1_path), (image2_idx, sift2_path)):
            if not sift_file_has_content(sift_path, hashes[i]):
                raise ValueError(
                    f"The .sift file {sift_path} is not the one the "
                    "reconstruction was built from: its content hash is not the "
                    "one the reconstruction records, so the feature indexes of "
                    "its tracks do not refer to this file"
                )

    sfmr_pairs: list[tuple[int, int]] = []
    if recon is not None:
        sfmr_pairs = _get_shared_feature_pairs(recon, image1_idx, image2_idx)

    # The overlays are drawn in RGB, the order the images are read in.
    img1 = read_image_rgb(image1_path)
    img2 = read_image_rgb(image2_path)

    # The grey the flow kernels read.
    gray1 = flow_gray(img1)
    gray2 = flow_gray(img2)

    # Compute optical flow using Rust DIS implementation
    print(f"Computing optical flow ({preset} preset)...")
    flow_u, flow_v = _rust_compute_optical_flow(gray1, gray2, preset=preset)
    mag = np.sqrt(flow_u**2 + flow_v**2)
    print(
        f"  Flow magnitude: mean={mag.mean():.1f}, max={mag.max():.1f}, "
        f"median={np.median(mag):.1f} px"
    )

    # Print flow component histograms
    # Use symmetric range so zero is visually centered
    u_flat = flow_u.ravel()
    v_flat = flow_v.ravel()
    max_abs = max(np.abs(u_flat).max(), np.abs(v_flat).max(), 1.0)
    print_histogram(u_flat, "Flow X (horizontal)", min_val=-max_abs, max_val=max_abs)
    print_histogram(v_flat, "Flow Y (vertical)", min_val=-max_abs, max_val=max_abs)

    with SiftFile(sift1_path) as reader:
        positions1 = reader.read_positions()
    with SiftFile(sift2_path) as reader:
        positions2 = reader.read_positions()

    print(f"  Image 1: {len(positions1)} keypoints")
    print(f"  Image 2: {len(positions2)} keypoints")

    # Advect image1 keypoints to image2 using flow
    positions1_f32 = positions1.astype(np.float32)
    advected = _rust_advect_points(positions1_f32, flow_u, flow_v)

    # Build spatial index for image2 keypoints (for proximity matching)
    h2, w2 = img2.shape[:2]

    # Find which advected points land near an image2 keypoint
    in_bounds = (
        (advected[:, 0] >= 0)
        & (advected[:, 0] < w2)
        & (advected[:, 1] >= 0)
        & (advected[:, 1] < h2)
    )
    in_bounds_indices = np.where(in_bounds)[0]
    advected_in_bounds = advected[in_bounds_indices]

    hits = _find_nearest_within_tolerance(
        advected_in_bounds, positions2, advection_tolerance
    )

    # Map back to original indices
    hit_pairs = []  # (img1_kp_idx, img2_kp_idx)
    hit_distances = []  # spatial distance for each hit
    for local_qi, (ti, dist) in hits.items():
        original_qi = in_bounds_indices[local_qi]
        hit_pairs.append((int(original_qi), int(ti)))
        hit_distances.append(dist)

    print(
        f"  Flow advection hits: {len(hit_pairs)} keypoints land within "
        f"{advection_tolerance}px of an image2 keypoint"
    )

    if len(hit_distances) > 0:
        hit_dist_arr = np.array(hit_distances)
        print_histogram(hit_dist_arr, "Advection hit distance (px)")

        # Compute descriptor distances for hit pairs
        with SiftFile(sift1_path) as reader:
            descriptors1 = reader.read_descriptors()
        with SiftFile(sift2_path) as reader:
            descriptors2 = reader.read_descriptors()

        idx1 = np.array([p[0] for p in hit_pairs])
        idx2 = np.array([p[1] for p in hit_pairs])
        desc_dists = np.linalg.norm(
            descriptors1[idx1].astype(np.float32)
            - descriptors2[idx2].astype(np.float32),
            axis=1,
        )
        print_histogram(desc_dists, "Descriptor distance (L2) for advection hits")

        # Filtered stats: only hits with descriptor distance below threshold
        good_mask = desc_dists <= descriptor_threshold
        n_good = good_mask.sum()
        print(
            f"  Descriptor-filtered hits (L2 <= {descriptor_threshold}): "
            f"{n_good} / {len(hit_pairs)} "
            f"({100 * n_good / len(hit_pairs):.1f}%)"
        )
        if n_good > 0:
            print_histogram(
                hit_dist_arr[good_mask],
                f"Advection hit distance (px), L2 <= {descriptor_threshold}",
            )
            print_histogram(
                desc_dists[good_mask],
                f"Descriptor distance (L2), filtered <= {descriptor_threshold}",
            )

    if recon is not None:
        print(f"  SfMR correspondences: {len(sfmr_pairs)}")

        # Compute distance from advected position to SfMR target
        sfmr_distances = []
        for feat1_idx, feat2_idx in sfmr_pairs:
            if feat1_idx >= len(advected):
                sfmr_distances.append((feat1_idx, feat2_idx, float("inf")))
                continue
            adv_pos = advected[feat1_idx]
            target_pos = positions2[feat2_idx]
            dist = np.sqrt(
                (adv_pos[0] - target_pos[0]) ** 2 + (adv_pos[1] - target_pos[1]) ** 2
            )
            sfmr_distances.append((feat1_idx, feat2_idx, float(dist)))

        green_pairs = [
            (f1, f2) for f1, f2, d in sfmr_distances if d <= advection_tolerance
        ]
        red_pairs = [
            (f1, f2) for f1, f2, d in sfmr_distances if d > advection_tolerance
        ]

        finite_dists = np.array([d for _, _, d in sfmr_distances if np.isfinite(d)])
        if len(finite_dists) > 0:
            print_histogram(
                finite_dists,
                "SfMR advection error (flow predicted vs SfMR matched)",
                show_stats=False,
            )
            print(
                f"      Mean: {finite_dists.mean():.1f}px, "
                f"Median: {np.median(finite_dists):.1f}px, "
                f"P90: {np.percentile(finite_dists, 90):.1f}px, "
                f"Max: {finite_dists.max():.1f}px"
            )

        sfmr_set = set(sfmr_pairs)
        yellow_pairs = []
        for local_qi, (ti, _dist) in hits.items():
            original_qi = int(in_bounds_indices[local_qi])
            pair = (original_qi, int(ti))
            if pair not in sfmr_set:
                yellow_pairs.append(pair)

        print(
            f"  Flow agrees with SfMR (green, <={advection_tolerance}px): {len(green_pairs)}"
        )
        print(f"  SfMR not explained by flow (red): {len(red_pairs)}")
        print(f"  Flow hits not in SfMR (yellow): {len(yellow_pairs)}")

    if output_path is None:
        return

    if recon is not None:
        _draw_comparison_mode(
            img1=img1,
            img2=img2,
            positions1=positions1,
            positions2=positions2,
            advected=advected,
            flow_u=flow_u,
            flow_v=flow_v,
            sfmr_pairs=sfmr_pairs,
            output_path=output_path,
            feature_size=feature_size,
            line_thickness=line_thickness,
            max_features=max_features,
            side_by_side=side_by_side,
            advection_tolerance=advection_tolerance,
        )
    else:
        _draw_flow_only_mode(
            img1=img1,
            img2=img2,
            positions1=positions1,
            positions2=positions2,
            advected=advected,
            flow_u=flow_u,
            flow_v=flow_v,
            output_path=output_path,
            feature_size=feature_size,
            line_thickness=line_thickness,
            max_features=max_features,
            side_by_side=side_by_side,
            advection_tolerance=advection_tolerance,
        )


def _draw_flow_only_mode(
    img1: np.ndarray,
    img2: np.ndarray,
    positions1: np.ndarray,
    positions2: np.ndarray,
    advected: np.ndarray,
    flow_u: np.ndarray,
    flow_v: np.ndarray,
    output_path: Path,
    feature_size: int,
    line_thickness: int,
    max_features: int | None,
    side_by_side: bool,
    advection_tolerance: float,
) -> None:
    """Draw flow visualization without reconstruction comparison.

    Draws only the hits: each hit's keypoint on image1, and on image2 its
    advected position joined by a line to the image2 keypoint it landed
    near, one palette colour per hit. The flow color field is saved as a
    separate image.
    """
    h2, w2 = img2.shape[:2]

    # Find which advected points land near an image2 keypoint
    in_bounds = (
        (advected[:, 0] >= 0)
        & (advected[:, 0] < w2)
        & (advected[:, 1] >= 0)
        & (advected[:, 1] < h2)
    )
    in_bounds_indices = np.where(in_bounds)[0]
    advected_in_bounds = advected[in_bounds_indices]

    hits = _find_nearest_within_tolerance(
        advected_in_bounds, positions2, advection_tolerance
    )

    # Map back to original indices
    hit_pairs = []  # (img1_kp_idx, img2_kp_idx)
    for local_qi, (ti, _dist) in hits.items():
        original_qi = in_bounds_indices[local_qi]
        hit_pairs.append((int(original_qi), int(ti)))

    # --- Save standalone flow color image ---
    flow_path, *_ = flow_image_paths(output_path, side_by_side)
    _save_flow_color_image(flow_u, flow_v, flow_path)

    # --- Draw image 1: source with keypoints ---
    vis1 = img1.copy()

    # Draw source keypoints for hits
    if max_features is not None:
        hit_pairs = hit_pairs[:max_features]

    colors = get_color_palette(len(hit_pairs))
    for i, (qi, _ti) in enumerate(hit_pairs):
        pt = (int(positions1[qi, 0]), int(positions1[qi, 1]))
        cv2.circle(vis1, pt, feature_size, colors[i % len(colors)], -1)

    # --- Draw image 2: advected positions with arrows ---
    vis2 = img2.copy()

    for i, (qi, ti) in enumerate(hit_pairs):
        src = (int(advected[qi, 0]), int(advected[qi, 1]))
        dst = (int(positions2[ti, 0]), int(positions2[ti, 1]))
        color = colors[i % len(colors)]
        # Draw advected position
        cv2.circle(vis2, src, feature_size, color, -1)
        # Draw actual keypoint position
        cv2.circle(vis2, dst, feature_size + 1, color, 1)
        # Draw line from advected to actual
        cv2.line(vis2, src, dst, color, line_thickness)

    _save_output(vis1, vis2, output_path, side_by_side)


def _draw_comparison_mode(
    img1: np.ndarray,
    img2: np.ndarray,
    positions1: np.ndarray,
    positions2: np.ndarray,
    advected: np.ndarray,
    flow_u: np.ndarray,
    flow_v: np.ndarray,
    sfmr_pairs: list[tuple[int, int]],
    output_path: Path,
    feature_size: int,
    line_thickness: int,
    max_features: int | None,
    side_by_side: bool,
    advection_tolerance: float,
) -> None:
    """Draw flow vs reconstruction comparison visualization.

    Three categories of features are drawn:
    - GREEN: sfmr correspondences where flow agrees (advected pos near matched keypoint)
    - RED: sfmr correspondences where flow disagrees (advected pos far from matched keypoint)
    - YELLOW: flow hits that are NOT sfmr correspondences
    """
    h2, w2 = img2.shape[:2]

    # Compute distance from advected position to SfMR target for each correspondence
    sfmr_distances = []  # (feat1_idx, feat2_idx, distance)
    for feat1_idx, feat2_idx in sfmr_pairs:
        if feat1_idx >= len(advected):
            sfmr_distances.append((feat1_idx, feat2_idx, float("inf")))
            continue
        adv_pos = advected[feat1_idx]
        target_pos = positions2[feat2_idx]
        dist = np.sqrt(
            (adv_pos[0] - target_pos[0]) ** 2 + (adv_pos[1] - target_pos[1]) ** 2
        )
        sfmr_distances.append((feat1_idx, feat2_idx, float(dist)))

    # Split into green/red by tolerance
    green_pairs = [(f1, f2) for f1, f2, d in sfmr_distances if d <= advection_tolerance]
    red_pairs = [(f1, f2) for f1, f2, d in sfmr_distances if d > advection_tolerance]

    # Find flow advection hits that are NOT sfmr correspondences
    in_bounds = (
        (advected[:, 0] >= 0)
        & (advected[:, 0] < w2)
        & (advected[:, 1] >= 0)
        & (advected[:, 1] < h2)
    )
    in_bounds_indices = np.where(in_bounds)[0]
    advected_in_bounds = advected[in_bounds_indices]

    sfmr_set = set(sfmr_pairs)
    flow_hits = _find_nearest_within_tolerance(
        advected_in_bounds, positions2, advection_tolerance
    )

    yellow_pairs = []  # (feat1_idx, feat2_idx) - flow hit but not in sfmr
    for local_qi, (ti, _dist) in flow_hits.items():
        original_qi = int(in_bounds_indices[local_qi])
        pair = (original_qi, int(ti))
        if pair not in sfmr_set:
            yellow_pairs.append(pair)

    # Apply max_features limit proportionally
    if max_features is not None:
        total = len(green_pairs) + len(red_pairs) + len(yellow_pairs)
        if total > max_features:
            ratio = max_features / total
            green_pairs = green_pairs[: max(1, int(len(green_pairs) * ratio))]
            red_pairs = red_pairs[: max(1, int(len(red_pairs) * ratio))]
            yellow_pairs = yellow_pairs[: max(1, int(len(yellow_pairs) * ratio))]

    # --- Save standalone flow color image ---
    flow_path, *_ = flow_image_paths(output_path, side_by_side)
    _save_flow_color_image(flow_u, flow_v, flow_path)

    # Colors (RGB)
    GREEN = (0, 200, 0)
    RED = (200, 0, 0)
    YELLOW = (200, 200, 0)

    # --- Draw image 1: source keypoints colored by category ---
    vis1 = img1.copy()

    for feat1_idx, _feat2_idx in yellow_pairs:
        if feat1_idx < len(positions1):
            pt = (int(positions1[feat1_idx, 0]), int(positions1[feat1_idx, 1]))
            cv2.circle(vis1, pt, feature_size, YELLOW, -1)

    for feat1_idx, _feat2_idx in red_pairs:
        if feat1_idx < len(positions1):
            pt = (int(positions1[feat1_idx, 0]), int(positions1[feat1_idx, 1]))
            cv2.circle(vis1, pt, feature_size, RED, -1)

    for feat1_idx, _feat2_idx in green_pairs:
        if feat1_idx < len(positions1):
            pt = (int(positions1[feat1_idx, 0]), int(positions1[feat1_idx, 1]))
            cv2.circle(vis1, pt, feature_size, GREEN, -1)

    # --- Draw image 2: target keypoints and advected positions ---
    vis2 = img2.copy()

    # Yellow: flow-only hits (dot at advected position)
    for feat1_idx, feat2_idx in yellow_pairs:
        if feat1_idx < len(advected):
            adv = (int(advected[feat1_idx, 0]), int(advected[feat1_idx, 1]))
            tgt = (int(positions2[feat2_idx, 0]), int(positions2[feat2_idx, 1]))
            cv2.circle(vis2, adv, feature_size, YELLOW, -1)
            cv2.circle(vis2, tgt, feature_size + 1, YELLOW, 1)
            cv2.line(vis2, adv, tgt, YELLOW, line_thickness)

    # Red: sfmr correspondence that flow misses
    for feat1_idx, feat2_idx in red_pairs:
        tgt = (int(positions2[feat2_idx, 0]), int(positions2[feat2_idx, 1]))
        cv2.circle(vis2, tgt, feature_size, RED, -1)
        if feat1_idx < len(advected):
            adv = (int(advected[feat1_idx, 0]), int(advected[feat1_idx, 1]))
            if 0 <= adv[0] < w2 and 0 <= adv[1] < img2.shape[0]:
                cv2.line(vis2, tgt, adv, RED, line_thickness)

    # Green: flow agrees with sfmr (draw both, they should be close)
    for feat1_idx, feat2_idx in green_pairs:
        tgt = (int(positions2[feat2_idx, 0]), int(positions2[feat2_idx, 1]))
        cv2.circle(vis2, tgt, feature_size, GREEN, -1)
        if feat1_idx < len(advected):
            adv = (int(advected[feat1_idx, 0]), int(advected[feat1_idx, 1]))
            cv2.circle(vis2, adv, feature_size - 1, GREEN, 1)

    _save_output(vis1, vis2, output_path, side_by_side)


def _direction_color(u: float, v: float) -> tuple[int, int, int]:
    """Get the hue-wheel color for a unit flow direction, fully saturated."""
    angle = np.arctan2(v, u)
    hue = int((angle + np.pi) / (2 * np.pi) * 179)
    hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return int(rgb[0, 0, 0]), int(rgb[0, 0, 1]), int(rgb[0, 0, 2])


def _draw_flow_legend(image: np.ndarray) -> None:
    """Draw a direction color legend in the top-left corner of the flow image."""
    directions = [
        ("Right", 1, 0),
        ("Left", -1, 0),
        ("Down", 0, 1),
        ("Up", 0, -1),
    ]

    # Scale legend relative to image height so it's readable at any resolution
    h = image.shape[0]
    scale = max(h / 500, 1.0)
    swatch_size = int(14 * scale)
    padding = int(8 * scale)
    gap = int(6 * scale)
    line_height = swatch_size + gap
    text_scale = 0.45 * scale
    text_thickness = max(1, int(scale))

    # Measure text to size the background
    max_text_w = 0
    for label, _, _ in directions:
        (tw, _), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_thickness
        )
        max_text_w = max(max_text_w, tw)

    bg_w = padding + swatch_size + gap + max_text_w + padding
    bg_h = padding + line_height * len(directions) + padding

    # Semi-transparent dark background
    roi = image[0:bg_h, 0:bg_w]
    overlay = roi.copy()
    overlay[:] = (0, 0, 0)
    cv2.addWeighted(overlay, 0.5, roi, 0.5, 0, roi)

    y = padding
    for label, u, v in directions:
        color = _direction_color(u, v)
        # Draw swatch
        x0 = padding
        cv2.rectangle(image, (x0, y), (x0 + swatch_size, y + swatch_size), color, -1)
        # Draw label
        text_x = x0 + swatch_size + gap
        text_y = y + swatch_size - 2
        cv2.putText(
            image,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
        y += line_height


def _save_flow_color_image(
    flow_u: np.ndarray,
    flow_v: np.ndarray,
    flow_path: Path,
) -> None:
    """Save standalone flow color visualization to `flow_path`, making its
    missing parent directories.

    Uses an HSV hue wheel: direction maps to hue,
    magnitude maps to saturation, white means zero flow.
    """
    flow_color = _flow_to_color(flow_u, flow_v)
    _draw_flow_legend(flow_color)
    flow_path.parent.mkdir(parents=True, exist_ok=True)
    write_image_rgb(flow_path, flow_color)
    print(f"Saved flow color image to {flow_path}")


def _save_output(
    vis1: np.ndarray,
    vis2: np.ndarray,
    output_path: Path,
    side_by_side: bool,
) -> None:
    """Save visualization as side-by-side or separate images."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if side_by_side:
        # Resize to same height if needed
        h1, h2 = vis1.shape[0], vis2.shape[0]
        if h1 != h2:
            target_h = max(h1, h2)
            if h1 < target_h:
                scale = target_h / h1
                vis1 = cv2.resize(vis1, (int(vis1.shape[1] * scale), target_h))
            if h2 < target_h:
                scale = target_h / h2
                vis2 = cv2.resize(vis2, (int(vis2.shape[1] * scale), target_h))
        combined = np.hstack([vis1, vis2])
        write_image_rgb(output_path, combined)
        print(f"Saved side-by-side visualization to {output_path}")
    else:
        _, path_a, path_b = flow_image_paths(output_path, side_by_side)
        write_image_rgb(path_a, vis1)
        write_image_rgb(path_b, vis2)
        print(f"Saved visualizations to {path_a} and {path_b}")
