# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""
Undistort images from an SfM reconstruction using camera parameters.

For each image in a reconstruction, this module:
1. Undistorts the image via WarpMap
2. Transforms .sift feature positions and affine shapes
3. Remaps tracks (dropping features outside the pinhole frame)
4. Assembles a new .sfmr reconstruction with pinhole cameras
5. Writes a version 2 workspace config (.sfm-workspace.json), with the
   source workspace's ``mipmap_options``, its JPEG qualities and its gamma

The workspace and the ``.sift`` files it writes are version 2. Their
``image_to_gray`` is the source's conversion, as its record states it
(``sfmtool.workspace.recorded_image_to_gray``), and each ``.sift`` file's
readings are computed from the undistorted image file written for it, so they
describe that image and not its source.

Each image is read through its own intrinsics, its camera's with its intrinsic
adjustment applied (its focal scale, its principal-point offset, its radial
correction and its rolling-shutter rates), and written through its camera's
pinhole, which has no adjustment. The warp and the keypoint remap go through
the image's own ``project`` and ``unproject``, which apply the radial
correction and the rolling shutter, so undistortion removes the adjustment
along with the distortion: the undistorted reconstruction has no adjustments,
no camera lists any in ``per_image_adjustments``, and no camera keeps a
``rolling_shutter_scanlines`` setting, since its images have no readout left.
"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ._sfmtool import THUMBNAIL_SIZE
from ._sfmtool.reconstruction import SfmrReconstruction
from ._sfmtool.fileio import (
    image_has_alpha,
    read_image_rgb,
    read_image_rgba,
    write_image_rgb,
    write_image_rgba,
)
from ._sfmtool.flow import WarpMap

if TYPE_CHECKING:
    from .progress import Phase, Progress


def _image_phase(progress: Progress | None, image_name: str) -> Phase | nullcontext:
    """The phase of ``progress`` an image is undistorted in, named by the
    image, or a block that reports nothing when there is no ``progress``.
    Entered, it gives the phase, or ``None``."""
    return nullcontext() if progress is None else progress.phase(image_name)


def _print_camera_params(label: str, cam) -> None:
    """Print camera model and parameters in a compact table."""
    params = cam.parameters
    keys = cam.parameter_names

    print(f"  {label}: {cam.model} {cam.width}x{cam.height}")
    if keys:
        name_width = max(len(k) for k in keys)
        print(f"    {'Parameter':<{name_width}}  {'Value':>14}")
        print(f"    {'-' * name_width}  {'-' * 14}")
        for key in keys:
            print(f"    {key:<{name_width}}  {params[key]:>14.6f}")


def _features_in_frame(
    positions: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the feature positions that lie inside a ``width`` x ``height`` frame.

    ``positions`` is Nx2 float64. Returns the boolean keep mask and the kept
    positions as float32, the precision a ``.sift`` file stores. The bounds are
    tested on the float32 values: a position just inside the right or bottom
    edge in float64 can round onto the edge itself.
    """
    positions_f32 = positions.astype(np.float32)
    keep = (
        (positions_f32[:, 0] >= 0)
        & (positions_f32[:, 0] < width)
        & (positions_f32[:, 1] >= 0)
        & (positions_f32[:, 1] < height)
    )
    return keep, positions_f32[keep]


def _compute_jacobians(
    distorted_cam,
    pinhole,
    positions: np.ndarray,
    eps: float = 0.5,
) -> np.ndarray:
    """Compute 2x2 Jacobians of the undistortion mapping at each keypoint.

    Uses central differences: unproject through distorted camera, project
    through pinhole camera.

    Args:
        distorted_cam: Source camera with distortion
        pinhole: Destination pinhole camera
        positions: Nx2 float64 array of (x, y) pixel coordinates
        eps: Half-pixel step for finite differences

    Returns:
        Nx2x2 float64 array of Jacobians
    """
    n = len(positions)
    if n == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    pos = positions.astype(np.float64)

    # Build offset arrays: x+eps, x-eps, y+eps, y-eps
    dx_plus = pos.copy()
    dx_plus[:, 0] += eps
    dx_minus = pos.copy()
    dx_minus[:, 0] -= eps
    dy_plus = pos.copy()
    dy_plus[:, 1] += eps
    dy_minus = pos.copy()
    dy_minus[:, 1] -= eps

    # Map through unproject+project
    def _map(pts):
        normalized = distorted_cam.unproject_batch(pts)
        return pinhole.project_batch(normalized)

    mapped_dx_plus = _map(dx_plus)
    mapped_dx_minus = _map(dx_minus)
    mapped_dy_plus = _map(dy_plus)
    mapped_dy_minus = _map(dy_minus)

    inv_2eps = 1.0 / (2.0 * eps)

    J = np.empty((n, 2, 2), dtype=np.float64)
    # J[:, row, col]: row = output dimension, col = input dimension
    J[:, 0, 0] = (mapped_dx_plus[:, 0] - mapped_dx_minus[:, 0]) * inv_2eps
    J[:, 0, 1] = (mapped_dy_plus[:, 0] - mapped_dy_minus[:, 0]) * inv_2eps
    J[:, 1, 0] = (mapped_dx_plus[:, 1] - mapped_dx_minus[:, 1]) * inv_2eps
    J[:, 1, 1] = (mapped_dy_plus[:, 1] - mapped_dy_minus[:, 1]) * inv_2eps

    return J


def _remap_tracks(
    recon: SfmrReconstruction,
    per_image_remap: list[dict[int, int]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Remap tracks after dropping features, removing orphaned 3D points.

    Returns:
        (positions_xyz, colors_rgb, reprojection_errors,
         track_image_indexes, track_feature_indexes, track_point3d_indexes,
         observation_counts, surviving_point_mask)
    """
    src_img_idxs = np.asarray(recon.track_image_indexes)
    src_feat_idxs = np.asarray(recon.track_feature_indexes)
    src_pt3d_idxs = np.asarray(recon.track_point_indexes)
    num_points = recon.point_count

    # Remap feature indexes, dropping observations whose features were dropped
    new_img_idxs = []
    new_feat_idxs = []
    new_pt3d_idxs = []

    for obs_idx in range(len(src_img_idxs)):
        img_idx = int(src_img_idxs[obs_idx])
        feat_idx = int(src_feat_idxs[obs_idx])
        pt3d_idx = int(src_pt3d_idxs[obs_idx])

        remap = per_image_remap[img_idx]
        new_feat = remap.get(feat_idx)
        if new_feat is not None:
            new_img_idxs.append(img_idx)
            new_feat_idxs.append(new_feat)
            new_pt3d_idxs.append(pt3d_idx)

    new_img_idxs = np.array(new_img_idxs, dtype=np.uint32)
    new_feat_idxs = np.array(new_feat_idxs, dtype=np.uint32)
    new_pt3d_idxs = np.array(new_pt3d_idxs, dtype=np.uint32)

    # Count observations per point, drop points with 0 observations
    obs_per_point = np.bincount(new_pt3d_idxs, minlength=num_points).astype(np.uint32)
    surviving_mask = obs_per_point > 0
    surviving_indices = np.where(surviving_mask)[0]

    # Renumber surviving points
    old_to_new = np.full(num_points, -1, dtype=np.int64)
    old_to_new[surviving_indices] = np.arange(len(surviving_indices), dtype=np.int64)

    final_pt3d_idxs = old_to_new[new_pt3d_idxs].astype(np.uint32)

    # Recompute observation counts for surviving points
    new_obs_counts = obs_per_point[surviving_mask]

    # Filter point data
    positions_xyz = np.asarray(recon.positions)[surviving_mask]
    colors_rgb = np.asarray(recon.colors)[surviving_mask]
    reprojection_errors = np.asarray(recon.rms_reprojection_errors)[surviving_mask]

    # Sort tracks by (point3d_index, image_index)
    sort_order = np.lexsort((new_img_idxs, final_pt3d_idxs))
    new_img_idxs = new_img_idxs[sort_order]
    new_feat_idxs = new_feat_idxs[sort_order]
    final_pt3d_idxs = final_pt3d_idxs[sort_order]

    return (
        positions_xyz,
        colors_rgb,
        reprojection_errors,
        new_img_idxs,
        new_feat_idxs,
        final_pt3d_idxs,
        new_obs_counts,
        surviving_mask,
    )


def _require_new_or_empty_directory(output_dir: Path) -> None:
    """Raise ``ValueError`` when ``output_dir`` exists and holds anything.

    Every file written goes into this directory at a name taken from the
    reconstruction or fixed by the layout, so a directory that starts empty
    holds nothing a run can replace, whichever way its path is spelled. No mark
    of an earlier output is looked for: its ``.sfm-workspace.json`` is written
    last, so an interrupted run has none, and it does not tell which files were
    added or changed since.
    """
    try:
        with os.scandir(output_dir) as entries:
            names = sorted(e.name + "/" if e.is_dir() else e.name for e in entries)
    except FileNotFoundError:
        return
    except NotADirectoryError:
        raise ValueError(
            f"The output directory {output_dir} is a file, or is below one. Nothing "
            "was written; give -o a directory that is new or empty."
        ) from None
    if names:
        held = ", ".join(names[:3])
        if len(names) > 3:
            held += f" and {len(names) - 3} more"
        raise ValueError(
            f"The output directory {output_dir} is not empty: it holds {held}. "
            "Nothing was written. sfm undistort writes only to a new or empty "
            "directory, so that it replaces no file. Give another directory with "
            "-o or, if this one is the output of an earlier or interrupted run "
            "and holds nothing you need, delete it first."
        )


def undistort_reconstruction_images(
    recon: SfmrReconstruction,
    output_dir: Path,
    fit: str = "inside",
    resampling_filter: str = "aniso",
    source_sfmr_path: str | None = None,
    progress: Progress | None = None,
) -> tuple[int, str, str | None]:
    """
    Undistort all images in a reconstruction, producing a full workspace.

    For each image: undistorts the image, transforms .sift features, and
    builds a new .sfmr reconstruction with pinhole cameras.

    Args:
        recon: The SfmrReconstruction containing camera parameters and image
            metadata. It must be a ``sift_files`` reconstruction; any other
            raises ``ValueError`` before anything is written.
        output_dir: Directory where the new workspace will be created. It must
            be missing or empty; any other raises ``ValueError`` before
            anything is written, so no existing file is replaced.
        fit: "inside" (no black borders) or "outside" (no cropping)
        resampling_filter: "aniso" (anisotropic, higher quality) or "bilinear"
        source_sfmr_path: Relative path of the source .sfmr within its workspace
        progress: A :class:`sfmtool.progress.Progress` that receives, for
            each image, a phase named by the image, with the note
            ``<w>x<h> -> <w>x<h> (<kept>/<total> features)`` once its image
            and ``.sift`` file are written, and after it a count of the
            ``images`` undistorted. The output ``.sfmr`` is saved under it.
            Cancelling it stops the run before the next image, or while the
            output reconstruction is built or saved, with
            ``InterruptedError``; the files already written are left.

    Returns:
        Tuple of (number_of_images_processed, output_directory_path, sfmr_path_or_None)
    """
    from .colmap.io import (
        _build_sfmr_data_dict,
        finite_positions_xyzw,
        materialize_infinity_for_export,
    )
    from ._sfmtool.sift import xxh128_of_file
    from .sift.file import get_sift_path_from_recon
    from .fileio import SiftFile, write_sift
    from .sift import image_readings_from_rgb
    from .workspace import (
        feature_prefix_dir as named_feature_prefix_dir,
        read_mipmap_options,
        recorded_image_to_gray,
    )
    from ._workspace import require_version_2_workspace

    # Each image's features are read from its .sift file and the tracks are
    # remapped by feature index, so the input must be a sift_files
    # reconstruction. An embedded_patches one stores each observation's
    # keypoint inline and has no feature indexes. Checked before any work.
    if recon.feature_source != "sift_files":
        raise ValueError(
            f"The reconstruction is an {recon.feature_source} reconstruction. "
            "sfm undistort transforms the features in the .sift files a "
            "reconstruction's observations index and remaps its tracks by "
            "feature index, so it needs a sift_files reconstruction; an "
            "embedded_patches one stores each observation's keypoint in the "
            "file and has no feature indexes. No command turns an "
            "embedded_patches reconstruction back into a sift_files one: "
            "undistort the sift_files reconstruction it was made from, if you "
            "have it."
        )

    _require_new_or_empty_directory(output_dir)

    # The source .sift files are read from a version 2 workspace; checked
    # before any work.
    workspace_dir = Path(recon.workspace_dir)
    require_version_2_workspace(workspace_dir)
    # The output workspace keeps the source's mipmap_options, the defaults
    # when the source has none; read, and checked, before any work. The aniso
    # filter averages the pyramid of each source image through their gamma.
    mipmap_options = read_mipmap_options(workspace_dir)

    recon = materialize_infinity_for_export(recon, "Undistortion")

    image_names = recon.image_names
    cameras_meta = recon.cameras
    camera_indexes = recon.camera_indexes

    # The source features are the ones the reconstruction was built from, as
    # its metadata records them, not whatever the workspace config names now.
    source_contents = recon.metadata()["workspace"]["contents"]
    source_feature_tool = source_contents["feature_tool"]
    source_feature_options = source_contents["feature_options"]

    image_count = len(image_names)
    print(
        f"Undistorting {image_count} images (fit={fit}, filter={resampling_filter})..."
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Feature tool config for the undistorted .sift files. The top-level
    # image_to_gray is the source's conversion, read from either version of its
    # record; the nested source options are kept as the source recorded them.
    image_to_gray = recorded_image_to_gray(source_feature_tool, source_feature_options)
    undistort_feature_tool = "sfmtool-undistort"
    undistort_feature_options = {
        "source_feature_tool": source_feature_tool,
        "source_feature_options": source_feature_options,
        "fit": fit,
        "filter": resampling_filter,
        "image_to_gray": image_to_gray.to_dict(),
    }
    undistort_feature_type = f"sift-{undistort_feature_tool}"
    feature_prefix_dir = named_feature_prefix_dir(
        undistort_feature_tool, undistort_feature_type, undistort_feature_options
    )

    feature_tool_metadata = {
        "feature_tool": undistort_feature_tool,
        "feature_type": undistort_feature_type,
        "feature_options": undistort_feature_options,
    }

    # Build pinhole cameras and warp maps per camera (not per image). An image
    # with an intrinsic adjustment is warped from a source of its own into its
    # camera's pinhole, so its warp map is built for it and not kept.
    pinhole_cameras = {}
    warp_maps = {}

    # Per-image outputs for .sfmr assembly
    per_image_remap = []  # list of {old_feat_idx: new_feat_idx} per image
    thumbnails = []
    # Each output image's readings, which its .sift records and the .sfmr
    # copies beside the thumbnails.
    sharpness_rows: list[float] = []
    tensor_rows: list[list[float]] = []
    feature_tool_hashes = []
    sift_content_hashes = []

    # Track feature drop stats
    total_features_original = 0
    total_features_kept = 0
    worst_drop_image = None
    worst_drop_rate = 0.0

    # Process each image
    for i, image_name in enumerate(image_names):
        if progress is not None:
            progress.check_cancel()
        with _image_phase(progress, image_name) as phase:
            # Construct path to original image file
            image_path = workspace_dir / image_name

            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            # The image's camera, and the intrinsics the image was taken with: the
            # camera's with the image's intrinsic adjustment applied.
            cam_idx = camera_indexes[i]
            shared_cam = cameras_meta[cam_idx]
            cam_meta = recon.image_intrinsics(i)

            # Load the image as RGB, or as RGBA when the file has an alpha channel
            # so that the undistorted image keeps it.
            has_alpha = image_has_alpha(image_path)
            image = (
                read_image_rgba(image_path) if has_alpha else read_image_rgb(image_path)
            )

            height, width = image.shape[:2]

            # Build (or reuse) the pinhole camera for this camera index, fitted to
            # the shared camera. It is not fitted to each image's intrinsics: an
            # image with a principal-point offset loses a sliver on one side
            # (--fit inside) or shows a slightly wider border there (--fit outside).
            if cam_idx not in pinhole_cameras:
                if fit == "outside":
                    pinhole = shared_cam.best_fit_outside_pinhole(width, height)
                else:
                    pinhole = shared_cam.best_fit_inside_pinhole(width, height)
                pinhole_cameras[cam_idx] = pinhole

                print(f"\nCamera {cam_idx}:")
                _print_camera_params("Original", shared_cam)
                _print_camera_params("Undistorted", pinhole)

            # Every image of the camera is written through its pinhole, with no
            # adjustment: the warp from the image's own intrinsics removes the
            # adjustment along with the distortion.
            pinhole = pinhole_cameras[cam_idx]
            if cam_meta == shared_cam:
                if cam_idx not in warp_maps:
                    warp_maps[cam_idx] = WarpMap.from_cameras(src=cam_meta, dst=pinhole)
                warp = warp_maps[cam_idx]
            else:
                warp = WarpMap.from_cameras(src=cam_meta, dst=pinhole)

            # Step 1: Warp the image
            if resampling_filter == "aniso":
                undistorted = warp.remap_aniso(image, gamma=mipmap_options["gamma"])
            else:
                undistorted = warp.remap_bilinear(image)

            # Step 2: Save undistorted image
            output_image_path = output_dir / image_name
            output_image_path.parent.mkdir(parents=True, exist_ok=True)

            if has_alpha:
                write_image_rgba(output_image_path, undistorted)
            else:
                write_image_rgb(output_image_path, undistorted)

            # Step 3: Generate the RGB thumbnail from the undistorted image
            thumbnail_rgb = cv2.resize(
                np.ascontiguousarray(undistorted[:, :, :3]),
                (THUMBNAIL_SIZE, THUMBNAIL_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            thumbnails.append(thumbnail_rgb)

            # Step 4: Read source .sift file and transform features
            source_sift_path = get_sift_path_from_recon(recon, image_name)
            with SiftFile(source_sift_path) as reader:
                src_positions = reader.read_positions()  # Nx2 float32
                src_affine_shapes = reader.read_affine_shapes()  # Nx2x2 float32
                src_descriptors = reader.read_descriptors()  # Nx128 uint8

            # Transform positions: unproject through distorted, project through pinhole
            n_features = len(src_positions)
            total_features_original += n_features

            if n_features > 0:
                pos_f64 = src_positions.astype(np.float64)
                normalized = cam_meta.unproject_batch(pos_f64)
                new_positions_f64 = pinhole.project_batch(normalized)

                # Filter: keep only features within pinhole bounds
                keep, new_positions = _features_in_frame(
                    new_positions_f64, pinhole.width, pinhole.height
                )

                keep_indices = np.where(keep)[0]
                remap = {int(old): new for new, old in enumerate(keep_indices)}

                new_descriptors = src_descriptors[keep]

                # Transform affine shapes via Jacobian
                if len(keep_indices) > 0:
                    J = _compute_jacobians(
                        cam_meta, pinhole, src_positions[keep].astype(np.float64)
                    )
                    # A' = J @ A
                    new_affine = np.einsum(
                        "nij,njk->nik", J, src_affine_shapes[keep].astype(np.float64)
                    ).astype(np.float32)
                else:
                    new_affine = np.empty((0, 2, 2), dtype=np.float32)
            else:
                remap = {}
                new_positions = np.empty((0, 2), dtype=np.float32)
                new_affine = np.empty((0, 2, 2), dtype=np.float32)
                new_descriptors = np.empty((0, 128), dtype=np.uint8)

            per_image_remap.append(remap)
            n_kept = len(new_positions)
            total_features_kept += n_kept

            # Track worst drop rate
            if n_features > 0:
                drop_rate = 1.0 - n_kept / n_features
                if drop_rate > worst_drop_rate:
                    worst_drop_rate = drop_rate
                    worst_drop_image = image_name

            # Step 5: Write .sift file. The readings are taken from the image file
            # just written, decoded as every extractor decodes, so a later reader
            # that computes them from the file gets the same values.
            image_file_hash = xxh128_of_file(output_image_path)
            image_file_size = output_image_path.stat().st_size
            readings = image_readings_from_rgb(
                read_image_rgb(output_image_path), image_to_gray
            )
            sharpness_rows.append(readings.sharpness)
            tensor_rows.append(list(readings.gradient_structure_tensor_xx_yy_xy))

            sift_metadata = {
                "version": 2,
                "image_name": Path(image_name).name,
                "image_file_xxh128": image_file_hash,
                "image_file_size": image_file_size,
                "image_width": int(pinhole.width),
                "image_height": int(pinhole.height),
                "feature_count": n_kept,
                "sharpness": readings.sharpness,
                "gradient_structure_tensor_xx_yy_xy": list(
                    readings.gradient_structure_tensor_xx_yy_xy
                ),
            }

            sift_dir = output_image_path.parent / feature_prefix_dir
            sift_dir.mkdir(parents=True, exist_ok=True)
            sift_path = sift_dir / (Path(image_name).name + ".sift")

            write_sift(
                sift_path,
                {
                    "feature_tool_metadata": feature_tool_metadata,
                    "metadata": sift_metadata,
                    "positions_xy": new_positions,
                    "affine_shapes": new_affine,
                    "descriptors": new_descriptors,
                    "thumbnail_y_x_rgb": thumbnail_rgb,
                },
            )

            # Step 6: Read back hashes from written .sift
            with SiftFile(sift_path) as reader:
                ft_hash = reader.content_hash["feature_tool_xxh128"]
                sc_hash = reader.content_hash["content_xxh128"]
                feature_tool_hashes.append(bytes.fromhex(ft_hash))
                sift_content_hashes.append(bytes.fromhex(sc_hash))

            if phase is not None:
                phase.note(
                    f"{width}x{height} -> {pinhole.width}x{pinhole.height}"
                    f" ({n_kept}/{n_features} features)"
                )
        if progress is not None:
            progress.count(i + 1, image_count, "images")

    # Print feature drop summary
    total_dropped = total_features_original - total_features_kept
    if total_features_original > 0:
        drop_pct = 100.0 * total_dropped / total_features_original
        print(
            f"\nFeature summary: {total_features_kept}/{total_features_original} kept "
            f"({total_dropped} dropped, {drop_pct:.1f}%)"
        )
        if worst_drop_image is not None and worst_drop_rate > 0:
            print(
                f"  Highest drop rate: {worst_drop_image} "
                f"({worst_drop_rate * 100:.1f}%)"
            )

    # === Track remapping ===
    (
        positions_xyz,
        colors_rgb,
        reprojection_errors,
        track_image_indexes,
        track_feature_indexes,
        track_point3d_indexes,
        observation_counts,
        _surviving_mask,
    ) = _remap_tracks(recon, per_image_remap)

    # === Pinholes for rig-sensor cameras no image uses ===
    # A subset of a rig reconstruction can keep a sensor whose images were all
    # dropped. Its camera has no image to read a size from, so its pinhole is
    # fitted at the camera's own width and height, and the sensor keeps a camera.
    if recon.rig_frame_data is not None:
        for ci in recon.rig_frame_data["sensor_camera_indexes"]:
            ci = int(ci)
            if ci in pinhole_cameras:
                continue
            shared_cam = cameras_meta[ci]
            if fit == "outside":
                pinhole = shared_cam.best_fit_outside_pinhole(
                    shared_cam.width, shared_cam.height
                )
            else:
                pinhole = shared_cam.best_fit_inside_pinhole(
                    shared_cam.width, shared_cam.height
                )
            pinhole_cameras[ci] = pinhole
            print(f"\nCamera {ci} (rig sensor, no images):")
            _print_camera_params("Original", shared_cam)
            _print_camera_params("Undistorted", pinhole)

    # === Build contiguous pinhole camera list ===
    sorted_cam_idxs = sorted(pinhole_cameras)
    cam_idx_to_new_idx = {idx: j for j, idx in enumerate(sorted_cam_idxs)}
    cameras_list = [pinhole_cameras[idx] for idx in sorted_cam_idxs]
    new_camera_indexes = np.array(
        [cam_idx_to_new_idx[ci] for ci in camera_indexes], dtype=np.uint32
    )

    # === Rig frame data ===
    rig_frame_data = None
    if recon.rig_frame_data is not None:
        rig_frame_data = recon.rig_frame_data
        # Update sensor_camera_indexes to point to new contiguous camera indices
        old_sensor_cam_idxs = rig_frame_data["sensor_camera_indexes"]
        new_sensor_cam_idxs = np.array(
            [cam_idx_to_new_idx[int(ci)] for ci in old_sensor_cam_idxs],
            dtype=np.uint32,
        )
        rig_frame_data = dict(rig_frame_data)
        rig_frame_data["sensor_camera_indexes"] = new_sensor_cam_idxs

    # === .sfmr metadata ===
    workspace_contents = {
        "feature_tool": undistort_feature_tool,
        "feature_type": undistort_feature_type,
        "feature_options": undistort_feature_options,
        "feature_prefix_dir": feature_prefix_dir,
    }

    # The save below stamps `tool_version` and `workspace.relative_path`: the
    # version of the sfmtool writing the file, and the path from the file's
    # directory to `output_dir`, measured where the file is written.
    metadata = {
        "version": 2,
        "operation": "undistort",
        "tool": "sfmtool",
        "tool_version": "",
        "workspace": {
            "absolute_path": str(output_dir.resolve()),
            "relative_path": "",
            "contents": workspace_contents,
        },
        "timestamp": datetime.now().astimezone().isoformat(),
        "image_count": image_count,
        "point_count": len(positions_xyz),
        "observation_count": len(track_image_indexes),
        "camera_count": len(cameras_list),
        "tool_options": {
            "fit": fit,
            "filter": resampling_filter,
            "source_sfmr": source_sfmr_path or "unknown",
        },
    }

    # === Assemble and save .sfmr ===
    sfmr_dict = _build_sfmr_data_dict(
        cameras=cameras_list,
        image_names=image_names,
        camera_indexes=new_camera_indexes,
        quaternions_wxyz=np.asarray(recon.quaternions_wxyz),
        translations_xyz=np.asarray(recon.translations),
        positions_xyzw=finite_positions_xyzw(positions_xyz),
        colors_rgb=colors_rgb,
        reprojection_errors=reprojection_errors,
        track_image_indexes=track_image_indexes,
        track_feature_indexes=track_feature_indexes,
        point_indexes=track_point3d_indexes,
        observation_counts=observation_counts,
        feature_tool_hashes=feature_tool_hashes,
        sift_content_hashes=sift_content_hashes,
        thumbnails=thumbnails,
        metadata=metadata,
        rig_frame_data=rig_frame_data,
        image_readings={
            "image_to_gray": image_to_gray.to_dict(),
            "sharpness": np.asarray(sharpness_rows, dtype=np.float32),
            "gradient_structure_tensors_xx_yy_xy": np.asarray(
                tensor_rows, dtype=np.float32
            ).reshape(len(tensor_rows), 3),
        },
    )
    # The images were warped into their cameras' pinholes, so no image has an
    # adjustment: the dict carries no adjustment columns, no camera's
    # per_image_adjustments and no scanlines setting, and the output reads
    # like an unadjusted file.

    sfmr_out_dir = output_dir / "sfmr"
    sfmr_out_dir.mkdir(parents=True, exist_ok=True)
    sfmr_path = sfmr_out_dir / "undistorted.sfmr"

    # Silenced, so that it can be cancelled here but the only `images` count it
    # receives is that of the images undistorted.
    new_recon = SfmrReconstruction.from_data(
        output_dir.resolve(),
        sfmr_dict,
        progress=None if progress is None else progress.silenced(),
    )
    new_recon.save(sfmr_path, operation="undistort", progress=progress)

    # === Write workspace config ===
    workspace_config = {
        "version": 2,
        "feature_tool": undistort_feature_tool,
        "feature_type": undistort_feature_type,
        "feature_options": undistort_feature_options,
        "feature_prefix_dir": feature_prefix_dir,
        "mipmap_options": mipmap_options,
    }

    config_path = output_dir / ".sfm-workspace.json"
    with open(config_path, "w") as f:
        json.dump(workspace_config, f, indent=2)

    print(f"\nUndistorted {image_count} images")
    print(f"Output directory: {output_dir}")
    print(f"Reconstruction: {sfmr_path}")
    print(
        f"  {len(cameras_list)} cameras, {len(positions_xyz)} 3D points, "
        f"{len(track_image_indexes)} observations"
    )

    return image_count, str(output_dir), str(sfmr_path)
