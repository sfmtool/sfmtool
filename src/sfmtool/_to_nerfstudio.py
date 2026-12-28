# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert a pinhole .sfmr reconstruction to a Nerfstudio dataset directory.

Produces the layout `ns-process-data` writes from an undistorted COLMAP project:
`transforms.json`, `sparse_pc.ply`, `images/`, and downsampled `images_N/`
pyramids. The output is consumable directly by `ns-train`.
"""

from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ._sfmtool.fileio import (
    image_has_alpha,
    read_image_rgb,
    read_image_rgba,
    write_image_rgb,
    write_image_rgba,
)
from ._sfmtool.reconstruction import SfmrReconstruction
from ._sfmtool.geometry import RotQuaternion
from ._output_directory import (
    make_picture_directory,
    require_new_or_empty_directory,
)

if TYPE_CHECKING:
    from .progress import Phase, Progress


# The canonical `.sfmr` is already OpenGL-camera (+x right, +y up, -z forward)
# and Z-up world, which is exactly Nerfstudio's target convention. So the
# applied_transform is the identity; it is still written to transforms.json
# (as identity) for Nerfstudio compatibility.
_APPLIED_TRANSFORM_3x4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def frame_transform_matrix(
    quaternion_wxyz: np.ndarray, translation_xyz: np.ndarray
) -> np.ndarray:
    """Return the 4x4 transform_matrix Nerfstudio expects for one frame.

    Input is canonical camera-from-world (OpenGL axes: +x right, +y up,
    -z forward). Output is world-from-camera in the same OpenGL axes, which is
    what Nerfstudio consumes directly — no axis flip and no applied_transform
    pre-rotation are needed (the world is already Z-up).
    """
    q = RotQuaternion(
        float(quaternion_wxyz[0]),
        float(quaternion_wxyz[1]),
        float(quaternion_wxyz[2]),
        float(quaternion_wxyz[3]),
    )
    R_cam_from_world = q.to_rotation_matrix()

    cam_from_world = np.eye(4, dtype=np.float64)
    cam_from_world[:3, :3] = np.asarray(R_cam_from_world, dtype=np.float64)
    cam_from_world[:3, 3] = np.asarray(translation_xyz, dtype=np.float64)

    return np.linalg.inv(cam_from_world)


def apply_transform_to_points(positions: np.ndarray) -> np.ndarray:
    """Apply the applied_transform to (N, 3) world-space points.

    The canonical world is already Z-up, so the applied_transform is the
    identity and points pass through unchanged.
    """
    return np.asarray(positions, dtype=np.float64).reshape(-1, 3).copy()


def write_sparse_ply(path: Path, positions: np.ndarray, colors: np.ndarray) -> None:
    """Write an ASCII PLY of (M, 3) points and (M, 3) uint8 colors.

    Positions are written verbatim — the caller is responsible for applying
    `apply_transform_to_points` first if alignment with the camera poses is
    required.
    """
    pos = np.ascontiguousarray(positions, dtype=np.float64)
    col = np.ascontiguousarray(colors, dtype=np.uint8)
    if pos.shape[1] != 3 or col.shape[1] != 3 or len(pos) != len(col):
        raise ValueError(
            f"positions {pos.shape} and colors {col.shape} must be (M, 3) with matching M"
        )

    with open(path, "w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pos)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uint8 red\n")
        f.write("property uint8 green\n")
        f.write("property uint8 blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pos, col):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def _camera_intrinsics_dict(cam) -> dict:
    fx, fy = cam.focal_lengths
    cx, cy = cam.principal_point
    return {
        "w": int(cam.width),
        "h": int(cam.height),
        "fl_x": float(fx),
        "fl_y": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "camera_model": "OPENCV",
    }


def build_transforms_json(
    recon: SfmrReconstruction, frame_basenames: list[str]
) -> dict:
    """Assemble the transforms.json dict for the given reconstruction.

    Each frame is written with its image's intrinsics, its camera's with its
    intrinsic adjustment applied. A reconstruction whose images are all taken
    through one camera with no adjustment hoists the intrinsics to the top
    level; any other emits them per frame, for every frame, since Nerfstudio
    reads each intrinsic either from the top level or from every frame.
    `applied_transform` and `ply_file_path` are always present at the top level.
    """
    if len(frame_basenames) != recon.image_count:
        raise ValueError(
            f"frame_basenames count {len(frame_basenames)} != image count {recon.image_count}"
        )

    from .camera.cameras import _adjusted_image_mask

    camera_indexes = np.asarray(recon.camera_indexes)
    quaternions = np.asarray(recon.quaternions_wxyz)
    translations = np.asarray(recon.translations)

    intrinsics = [
        _camera_intrinsics_dict(recon.image_intrinsics(i))
        for i in range(recon.image_count)
    ]
    single_camera = (
        recon.camera_count == 1 or len(np.unique(camera_indexes)) == 1
    ) and not _adjusted_image_mask(recon).any()

    transforms: dict = {}
    if single_camera:
        transforms.update(intrinsics[0])

    frames = []
    for i in range(recon.image_count):
        matrix = frame_transform_matrix(quaternions[i], translations[i])
        entry: dict = {
            "file_path": f"images/{frame_basenames[i]}",
            "transform_matrix": matrix.tolist(),
            "colmap_im_id": i + 1,
        }
        if not single_camera:
            entry.update(intrinsics[i])
        frames.append(entry)
    transforms["frames"] = frames

    transforms["applied_transform"] = _APPLIED_TRANSFORM_3x4.tolist()
    transforms["ply_file_path"] = "sparse_pc.ply"
    return transforms


def _build_pyramid_for_image(
    src_image: np.ndarray,
    output_dir: Path,
    basename: str,
    num_downscales: int,
    jpeg_quality: int,
) -> None:
    if num_downscales <= 0:
        return
    h, w = src_image.shape[:2]
    for level in range(1, num_downscales + 1):
        factor = 2**level
        new_w = max(1, w // factor)
        new_h = max(1, h // factor)
        downscaled = cv2.resize(src_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        level_dir = output_dir / f"images_{factor}"
        level_dir.mkdir(parents=True, exist_ok=True)
        if src_image.shape[2] == 4:
            write_image_rgba(level_dir / basename, downscaled)
        else:
            write_image_rgb(
                level_dir / basename, downscaled, jpeg_quality=int(jpeg_quality)
            )


def _image_phase(progress: Progress | None, image_name: str) -> Phase | nullcontext:
    """The phase of ``progress`` an image is placed in, named by the image,
    or a block that reports nothing when there is no ``progress``."""
    return nullcontext() if progress is None else progress.phase(image_name)


def export_to_nerfstudio(
    recon: SfmrReconstruction,
    output_dir: Path,
    *,
    num_downscales: int = 3,
    jpeg_quality: int = 95,
    include_colmap: bool = False,
    progress: Progress | None = None,
) -> dict:
    """Write a complete nerfstudio dataset directory derived from `recon`.

    A full panorama, a camera with lens distortion, or one whose images carry a radial
    correction or rolling-shutter rates, is refused with ``ValueError`` before
    any file is written: each frame's lens is an undistorted pinhole. So are two
    images whose file names are the same or differ only in letter case, and an
    ``output_dir`` that is not missing or empty, so no existing file is replaced.
    The directory is marked, since its images are copies, so searches for
    photographs leave it out.

    ``progress``, a :class:`sfmtool.progress.Progress`, receives for each
    image a phase named by the image, in which the image is copied into
    ``images/`` and its pyramid written, and after it a count of the
    ``images`` placed. Cancelling it stops the export before the next image
    with ``InterruptedError``; the files already written are left.

    Returns a small summary dict (counts, output_dir) for the CLI to print.
    """
    from .camera.cameras import _refuse_lens_corrections, _refuse_panorama

    for i, cam in enumerate(recon.cameras):
        _refuse_panorama(
            cam.model, f"transforms.json needs a pinhole lens for camera {i},"
        )
        if cam.has_distortion:
            raise ValueError(
                f"Camera {i} ({cam.model}) has nonzero distortion. "
                "Run `sfm undistort` first to produce a pinhole reconstruction."
            )
    # A camera with no distortion can still have images that carry a radial
    # correction or rolling-shutter rates, which transforms.json cannot hold.
    _refuse_lens_corrections(
        recon,
        "transforms.json holds an OPENCV lens per frame, which has neither. "
        "Run `sfm undistort` first to produce a pinhole reconstruction.",
    )
    if include_colmap:
        from .colmap.io import _colmap_cameras, _colmap_rig_frame_data

        # Refuse a rig sensor camera the COLMAP export would split before any
        # file is written, rather than after the images are placed.
        _colmap_rig_frame_data(recon.rig_frame_data, _colmap_cameras(recon)[2])

    workspace_dir = Path(recon.workspace_dir)
    image_names = recon.image_names
    basenames = [Path(name).name for name in image_names]

    # Names that differ only in letter case are one file on some file systems.
    seen: dict[str, str] = {}
    for name, basename in zip(image_names, basenames):
        other = seen.setdefault(basename.casefold(), name)
        if other != name:
            raise ValueError(
                f"Duplicate destination filename {basename!r}: the file names of "
                f"images {other!r} and {name!r} are the same or differ only in "
                "letter case. Nothing was written."
            )

    output_dir = Path(output_dir)
    require_new_or_empty_directory(
        output_dir, command="sfm to-nerfstudio", argument="as OUTPUT_DIR"
    )
    make_picture_directory(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    image_count = recon.image_count
    for i, (image_name, basename) in enumerate(zip(image_names, basenames)):
        if progress is not None:
            progress.check_cancel()
        with _image_phase(progress, image_name):
            src = workspace_dir / image_name
            if not src.exists():
                raise FileNotFoundError(f"Image not found: {src}")
            dst = images_dir / basename
            shutil.copy2(src, dst)

            if num_downscales > 0:
                # RGBA when the file has an alpha channel, so the pyramid keeps it.
                if image_has_alpha(src):
                    src_image = read_image_rgba(src)
                else:
                    src_image = read_image_rgb(src)
                _build_pyramid_for_image(
                    src_image, output_dir, basename, num_downscales, jpeg_quality
                )
        if progress is not None:
            progress.count(i + 1, image_count, "images")

    transforms = build_transforms_json(recon, basenames)
    with open(output_dir / "transforms.json", "w", encoding="utf-8") as f:
        json.dump(transforms, f, indent=4)

    # A PLY vertex is a finite position and `recon.positions` holds a unit
    # direction for a point at infinity, so those points are placed at a
    # finite depth first, as the COLMAP export places them.
    from .colmap.io import materialize_infinity_for_export

    recon = materialize_infinity_for_export(recon, "Nerfstudio export")
    transformed_positions = apply_transform_to_points(np.asarray(recon.positions))
    write_sparse_ply(
        output_dir / "sparse_pc.ply", transformed_positions, np.asarray(recon.colors)
    )

    if include_colmap:
        from .colmap.io import save_colmap_binary

        sparse_dir = output_dir / "sparse"
        sparse_dir.mkdir(parents=True, exist_ok=True)
        # transforms.json declares an identity applied_transform and its frames
        # and sparse_pc.ply are in the canonical Z-up world, so the exported
        # COLMAP model must share that world for a colmap-aware consumer (which
        # maps the sparse world into the transforms world via applied_transform)
        # to line up. Keep the world untouched (S-only camera-frame flip); the
        # default W^-1 world rotation would offset sparse/ by 90 deg about X.
        save_colmap_binary(recon, sparse_dir, apply_world_rotation=False)

    return {
        "output_dir": str(output_dir),
        "image_count": recon.image_count,
        "point_count": recon.point_count,
        "camera_count": recon.camera_count,
        "single_camera": "fl_x" in transforms,
        "num_downscales": num_downscales,
        "include_colmap": include_colmap,
    }
