# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""COLMAP binary format import/export and conversion to SfmrReconstruction."""

from pathlib import Path

import numpy as np

from .._workspace import recorded_feature_type
from ..camera.cameras import pycolmap_camera_to_intrinsics
from ..sift.file import checked_sift_paths
from ..fileio import SiftFile
from ..workspace import find_workspace_for_path, image_name_order


def _get_feature_prefix_dir(workspace_config: dict) -> str:
    """Get feature_prefix_dir from workspace config."""
    prefix = workspace_config.get("feature_prefix_dir", "")
    if prefix:
        return prefix
    raise RuntimeError(
        "Workspace config missing 'feature_prefix_dir'. "
        "Re-initialize the workspace with 'sfm ws init'."
    )


def _resolve_workspace_and_sift(
    image_names: list[str],
    image_dir: Path,
    feature_contents: dict,
) -> tuple[Path, list[str], list[bytes], list[bytes], list[np.ndarray], dict | None]:
    """Resolve workspace and read .sift metadata for a list of image names.

    ``feature_contents`` is the ``workspace.contents`` the reconstruction's
    metadata records (``build_metadata`` makes it). The ``.sift`` files read
    are those in its ``feature_prefix_dir``, so the folder a ``.sfmr`` names
    is always the one its hashes, thumbnails and keypoints came from, even
    when it is not the workspace's current folder, as for a solve from a
    ``.matches`` file made before ``sfm ws init --force``.

    Returns:
        (workspace_dir, resolved_names, feature_tool_hashes,
         sift_content_hashes, thumbnails, image_readings)

    ``image_readings`` is the ``image_to_gray``, ``sharpness`` and
    ``gradient_structure_tensors_xx_yy_xy`` entries of the data dict, copied
    from the ``.sift`` files beside their thumbnails when every one is a
    version 2 file recording the ``image_to_gray`` of ``feature_contents``
    (or, where it records none, the first file's). Otherwise it is ``None``,
    and the reconstruction's save gathers the readings, computing the rows no
    ``.sift`` file holds from the photographs.
    """
    workspace_dir = find_workspace_for_path(image_dir)
    if workspace_dir is None:
        raise RuntimeError(
            f"Could not find workspace for image directory: {image_dir}\n"
            "Initialize a workspace with 'sfm ws init <workspace_dir>'"
        )

    feature_options = feature_contents.get("feature_options") or {}
    feature_prefix_dir = _get_feature_prefix_dir(feature_contents)

    resolved_names = []
    feature_tool_hashes = []
    sift_content_hashes = []
    thumbnails = []
    # The conversion the readings must be recorded through; the first .sift's
    # when the workspace records none.
    image_to_gray = feature_options.get("image_to_gray")
    sharpness: list[float] | None = []
    tensors: list[list[float]] = []

    for name in image_names:
        if Path(name).is_absolute():
            img_abs_path = Path(name)
        elif (image_dir / name).exists():
            img_abs_path = image_dir / name
        else:
            img_abs_path = workspace_dir / name
        rel_path = img_abs_path.relative_to(workspace_dir)
        posix_path = rel_path.as_posix()

        if posix_path.startswith("/"):
            raise ValueError(
                f"Image path must be relative to workspace. "
                f"Got absolute POSIX path: {posix_path}\n"
                f"Image: {name}\nWorkspace: {workspace_dir}"
            )
        if posix_path.startswith("../") or "/../" in posix_path:
            raise ValueError(
                f"Image path cannot escape workspace directory. "
                f"Got path with '..': {posix_path}\n"
                f"Image: {name}\nWorkspace: {workspace_dir}"
            )

        resolved_names.append(posix_path)

        sift_path = (
            img_abs_path.parent / feature_prefix_dir / f"{img_abs_path.name}.sift"
        )
        with SiftFile(sift_path) as reader:
            ft_hash = reader.content_hash["feature_tool_xxh128"]
            sc_hash = reader.content_hash["content_xxh128"]
            feature_tool_hashes.append(bytes.fromhex(ft_hash))
            sift_content_hashes.append(bytes.fromhex(sc_hash))
            thumbnails.append(reader.read_thumbnail())
            if sharpness is not None:
                recorded = reader.feature_tool_metadata["feature_options"].get(
                    "image_to_gray"
                )
                sift_metadata = reader.metadata
                if image_to_gray is None:
                    image_to_gray = recorded
                if recorded == image_to_gray:
                    sharpness.append(sift_metadata["sharpness"])
                    tensors.append(sift_metadata["gradient_structure_tensor_xx_yy_xy"])
                else:
                    sharpness = None

    image_readings = None
    if sharpness is not None and image_to_gray is not None:
        # Each reading is a double holding a float32 exactly, so the cast
        # gives back the float32 the extractor computed.
        image_readings = {
            "image_to_gray": image_to_gray,
            "sharpness": np.asarray(sharpness, dtype=np.float32),
            "gradient_structure_tensors_xx_yy_xy": np.asarray(
                tensors, dtype=np.float32
            ).reshape(len(tensors), 3),
        }

    return (
        workspace_dir,
        resolved_names,
        feature_tool_hashes,
        sift_content_hashes,
        thumbnails,
        image_readings,
    )


def finite_positions_xyzw(positions_xyz: np.ndarray) -> np.ndarray:
    """Homogeneous ``(P, 4)`` positions for finite points.

    The ``.sfmr`` v2 format stores point positions homogeneously as
    ``(x, y, z, w)``. COLMAP and pycolmap reconstructions contain only finite
    points, so this appends a ``w = 1`` column to Euclidean ``(P, 3)``
    coordinates.
    """
    positions_xyz = np.asarray(positions_xyz, dtype=np.float64).reshape(-1, 3)
    w = np.ones((len(positions_xyz), 1), dtype=np.float64)
    return np.hstack([positions_xyz, w])


def materialize_infinity_for_export(recon, operation: str):
    """Materialise points at infinity for a finite-only operation.

    A finite-only operation (COLMAP export, undistortion) reads
    ``recon.positions``, which for a ``w = 0`` point is a unit-length
    *direction*, not a coordinate. ``SfmrReconstruction.materialize_points_at_infinity``
    places each such point at a finite depth far enough that its parallax
    falls below one pixel in every observing camera, so the export stays
    faithful. Returns ``recon`` unchanged when it has no points at infinity.
    """
    at_infinity = np.asarray(recon.point_is_at_infinity, dtype=bool)
    count = int(at_infinity.sum())
    if not count:
        return recon
    print(f"  {operation}: materializing {count} point(s) at infinity")
    return recon.materialize_points_at_infinity()


def _build_sfmr_data_dict(
    *,
    cameras: list,
    image_names: list[str],
    camera_indexes: np.ndarray,
    quaternions_wxyz: np.ndarray,
    translations_xyz: np.ndarray,
    positions_xyzw: np.ndarray,
    colors_rgb: np.ndarray,
    reprojection_errors: np.ndarray,
    track_image_indexes: np.ndarray,
    track_feature_indexes: np.ndarray,
    keypoints_xy: np.ndarray | None = None,
    point_indexes: np.ndarray,
    observation_counts: np.ndarray,
    feature_tool_hashes: list[bytes],
    sift_content_hashes: list[bytes],
    thumbnails: list[np.ndarray],
    metadata: dict,
    rig_frame_data: dict | None = None,
    image_readings: dict | None = None,
) -> dict:
    """Assemble a v2 data dict for SfmrReconstruction.from_data.

    ``positions_xyzw`` is the homogeneous ``(P, 4)`` point array; use
    :func:`finite_positions_xyzw` to build it from Euclidean coordinates.

    ``keypoints_xy`` is the ``(M, 2)`` pixel position of each observation,
    parallel to ``track_image_indexes``. The reconstruction stays
    ``sift_files`` -- the observations are still the features
    ``track_feature_indexes`` point at -- and a ``.sfmr`` file stores the
    column, so a consumer reads where each observation sits without opening
    the ``.sift`` companions. Omit it and ``from_data`` reads it from those
    companions.

    ``image_readings`` holds the ``image_to_gray``, ``sharpness`` and
    ``gradient_structure_tensors_xx_yy_xy`` entries, from
    :func:`_resolve_workspace_and_sift`; without it the reconstruction's save
    gathers them.
    """
    data = {
        "metadata": metadata,
        "cameras": cameras,
        "image_names": image_names,
        "camera_indexes": np.asarray(camera_indexes, dtype=np.uint32),
        "quaternions_wxyz": np.asarray(quaternions_wxyz, dtype=np.float64),
        "translations_xyz": np.asarray(translations_xyz, dtype=np.float64),
        "positions_xyzw": np.asarray(positions_xyzw, dtype=np.float64),
        "colors_rgb": np.asarray(colors_rgb, dtype=np.uint8),
        "reprojection_errors": np.asarray(reprojection_errors, dtype=np.float32),
        "image_indexes": np.asarray(track_image_indexes, dtype=np.uint32),
        "feature_indexes": np.asarray(track_feature_indexes, dtype=np.uint32),
        "point_indexes": np.asarray(point_indexes, dtype=np.uint32),
        "observation_counts": np.asarray(observation_counts, dtype=np.uint32),
        "feature_tool_hashes": feature_tool_hashes,
        "sift_content_hashes": sift_content_hashes,
        "thumbnails_y_x_rgb": np.stack(thumbnails).astype(np.uint8),
    }
    if keypoints_xy is not None:
        data["keypoints_xy"] = np.asarray(keypoints_xy, dtype=np.float32)
    if rig_frame_data is not None:
        data["rig_frame_data"] = rig_frame_data
    if image_readings is not None:
        data.update(image_readings)
    return data


def build_metadata(
    *,
    workspace_dir: Path,
    output_path: Path,
    workspace_config: dict,
    operation: str,
    tool_name: str,
    tool_options: dict | None = None,
    inputs: dict | None = None,
    image_count: int,
    point_count: int,
    observation_count: int,
    camera_count: int,
    world_space_unit: str | None = None,
) -> dict:
    """Build the metadata dict for a .sfmr file."""
    from datetime import datetime

    import pycolmap

    if tool_name == "colmap":
        tool_version = pycolmap.__version__
    elif tool_name == "glomap":
        tool_version = "unknown"
    elif tool_name == "sfmtool":
        try:
            from importlib.metadata import version as get_version

            tool_version = get_version("sfmtool")
        except Exception:
            tool_version = "unknown"
    else:
        tool_version = "unknown"

    workspace_relative_str = workspace_dir.relative_to(
        output_path.parent, walk_up=True
    ).as_posix()

    workspace_contents = {
        "feature_tool": workspace_config.get("feature_tool", "colmap"),
        "feature_type": recorded_feature_type(workspace_config),
        "feature_options": workspace_config.get("feature_options", {}),
        "feature_prefix_dir": _get_feature_prefix_dir(workspace_config),
    }

    metadata = {
        "version": 2,
        "operation": operation,
        "tool": tool_name,
        "tool_version": tool_version,
        "workspace": {
            "absolute_path": str(workspace_dir),
            "relative_path": workspace_relative_str,
            "contents": workspace_contents,
        },
        "timestamp": datetime.now().astimezone().isoformat(),
        "image_count": image_count,
        "point_count": point_count,
        "observation_count": observation_count,
        "camera_count": camera_count,
        "tool_options": tool_options if tool_options is not None else {},
    }

    if inputs is not None:
        metadata["inputs"] = inputs
    if world_space_unit is not None:
        metadata["world_space_unit"] = world_space_unit

    return metadata


def _colmap_poses_points_to_canonical(
    quaternions_wxyz: np.ndarray,
    translations_xyz: np.ndarray,
    positions_xyz: np.ndarray,
    apply_world_rotation: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert COLMAP-frame poses/points to canonical on import.

    With ``apply_world_rotation`` (external import — a fresh solver output or
    ``from-colmap-bin``): apply the full COLMAP -> canonical conversion
    (``S`` on poses, ``W`` on points). Without it (an in-pipeline pycolmap
    round trip, per D3): apply ``S`` on the camera frames only and leave the
    world frame untouched.
    """
    from .convention import (
        flip_camera_pose_s,
        pose_colmap_to_canonical,
        world_rotate_w,
    )

    q = np.asarray(quaternions_wxyz, dtype=np.float64)
    t = np.asarray(translations_xyz, dtype=np.float64)
    p = np.asarray(positions_xyz, dtype=np.float64).reshape(-1, 3)
    if apply_world_rotation:
        q, t = pose_colmap_to_canonical(q, t)
        if len(p):
            p = world_rotate_w(p)
    else:
        q, t = flip_camera_pose_s(q, t)
    return q, t, p


def _canonical_poses_points_to_colmap(
    quaternions_wxyz: np.ndarray,
    translations_xyz: np.ndarray,
    positions_xyz: np.ndarray,
    apply_world_rotation: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert canonical poses/points to COLMAP frame on export (inverse of
    :func:`_colmap_poses_points_to_canonical`).

    With ``apply_world_rotation`` (external export — ``to-colmap-bin`` /
    ``to-colmap-db``): apply ``S`` on poses and ``W^-1`` on points. Without it
    (an in-pipeline round trip): apply ``S`` on camera frames only (D3).
    """
    from .convention import (
        flip_camera_pose_s,
        pose_canonical_to_colmap,
        world_rotate_w_inverse,
    )

    q = np.asarray(quaternions_wxyz, dtype=np.float64)
    t = np.asarray(translations_xyz, dtype=np.float64)
    p = np.asarray(positions_xyz, dtype=np.float64).reshape(-1, 3)
    if apply_world_rotation:
        q, t = pose_canonical_to_colmap(q, t)
        if len(p):
            p = world_rotate_w_inverse(p)
    else:
        q, t = flip_camera_pose_s(q, t)
    return q, t, p


def _conjugate_rig_sensor_poses(rig_frame_data: dict | None) -> dict | None:
    """S-conjugate the ``sensor_from_rig`` poses of rig-frame data.

    ``sensor_from_rig`` is a rig-relative pose, so COLMAP <-> canonical is a
    plain ``S``-conjugation (``W`` cancels, per the migration spec). The
    conversion is involutive, so this single helper serves both import
    (COLMAP -> canonical) and export (canonical -> COLMAP). Returns a shallow
    copy with converted sensor pose arrays; other keys are shared.
    """
    if rig_frame_data is None:
        return None

    from .convention import relative_pose_conjugate_s

    q = np.asarray(rig_frame_data["sensor_quaternions_wxyz"], dtype=np.float64)
    t = np.asarray(rig_frame_data["sensor_translations_xyz"], dtype=np.float64)
    if len(q):
        q, t = relative_pose_conjugate_s(q, t)
    out = dict(rig_frame_data)
    out["sensor_quaternions_wxyz"] = np.asarray(q, dtype=np.float64)
    out["sensor_translations_xyz"] = np.asarray(t, dtype=np.float64)
    return out


def _colmap_cameras(recon) -> tuple[list, np.ndarray, list[int | None]]:
    """The cameras a COLMAP export writes, and each image's index into them.

    COLMAP has one set of intrinsics per camera and none per image. A camera
    with a non-zero intrinsic adjustment on any of its images is written as one
    camera per image of it, each that image's intrinsics
    (``recon.image_intrinsics(i)``) in the camera's own model; every other
    camera is written once, as it is. The cameras keep their order, a split
    camera's images following in image order.

    Returns ``(cameras, camera_indexes, camera_map)``: the cameras to write,
    each image's index into them, and for each camera of ``recon`` its index
    among them, or ``None`` for a camera written once per image.

    An image's radial correction or rolling-shutter rates have no COLMAP form,
    so a reconstruction whose images carry either is refused with
    ``ValueError``, naming the camera and the correction, before anything is
    written.
    """
    from ..camera.cameras import _adjusted_cameras, _refuse_lens_corrections

    _refuse_lens_corrections(
        recon,
        "COLMAP has no camera model that holds either, so the export would drop "
        "them; run `sfm undistort` first to remove them with the distortion.",
    )
    split = set(_adjusted_cameras(recon))
    camera_indexes = np.asarray(recon.camera_indexes)
    cameras = []
    new_indexes = np.zeros(len(camera_indexes), dtype=np.uint32)
    camera_map: list[int | None] = []
    for c, camera in enumerate(recon.cameras):
        if c not in split:
            camera_map.append(len(cameras))
            new_indexes[camera_indexes == c] = len(cameras)
            cameras.append(camera)
            continue
        camera_map.append(None)
        for i in np.flatnonzero(camera_indexes == c):
            new_indexes[i] = len(cameras)
            cameras.append(recon.image_intrinsics(int(i)))
    return cameras, new_indexes, camera_map


def _colmap_rig_frame_data(rig_frame_data: dict | None, camera_map) -> dict | None:
    """``rig_frame_data`` with each sensor's camera renumbered for the cameras
    `_colmap_cameras` writes.

    A COLMAP rig sensor holds one camera, so a sensor whose camera is written
    once per image cannot be described; that is refused with ``ValueError``,
    naming the camera.
    """
    if rig_frame_data is None:
        return None
    sensor_cameras = [int(c) for c in rig_frame_data["sensor_camera_indexes"]]
    for c in sensor_cameras:
        if camera_map[c] is None:
            raise ValueError(
                f"Camera {c} is the camera of a rig sensor and its images have "
                "per-image intrinsic adjustments. COLMAP has no per-image "
                "intrinsics, so the export would write it as one camera per "
                "image, and a COLMAP rig sensor holds one camera."
            )
    out = dict(rig_frame_data)
    out["sensor_camera_indexes"] = np.array(
        [camera_map[c] for c in sensor_cameras], dtype=np.uint32
    )
    return out


def _detect_infinity_points(recon):
    """Classify points at infinity on a freshly imported reconstruction.

    COLMAP stores every point as a finite ``(x, y, z)``, but a track whose
    observation rays are parallel to within measurement noise has no real
    depth — it is a point at infinity. This reclassifies such points with the
    point-or-bearing test, at the noise the reconstruction measures, so
    downstream consumers see the homogeneous model. See
    ``specs/formats/sfmr-file-format.md``.
    """
    from .._progress import _poll_counts

    # Every few seconds, the images read or the points handled so far.
    with _poll_counts(print) as progress:
        classified, summary = recon.classify_points_at_infinity(progress=progress)
    if summary["demoted"]:
        print(f"  Detected {summary['demoted']} point(s) at infinity")
    return classified


def _drop_repeat_observations(recon):
    """Drop the repeat observations of a freshly imported reconstruction.

    COLMAP's global mapper, formerly the separate GLOMAP project, can hand back
    a point whose track holds several observations in one image. In each such
    image the observation with the lowest reprojection error is kept and the
    others are dropped, so every point is seen at most once per image. See
    ``specs/core/reconstruction/drop-repeat-observations.md``.
    """
    from .._progress import _poll_counts

    # Every few seconds, the images read or whose statistics are done so far.
    with _poll_counts(print) as progress:
        cleaned, summary = recon.drop_repeat_observations(progress=progress)
    if summary["observations_dropped"]:
        print(
            f"  Dropped {summary['observations_dropped']} repeat observation(s) "
            f"from {summary['points_changed']} point(s)"
        )
    return cleaned


def _finish_import(workspace_dir, sfmr_dict: dict, classify_infinity: bool):
    """The ``SfmrReconstruction`` both COLMAP imports build from their data.

    Repeat observations are dropped before points at infinity are classified,
    so the noise the classification measures is not raised by them.
    """
    from .._progress import _poll_counts
    from .._sfmtool.reconstruction import SfmrReconstruction

    # Every few seconds, the images read or whose statistics are done so far.
    with _poll_counts(print) as progress:
        recon = SfmrReconstruction.from_data(
            workspace_dir, sfmr_dict, progress=progress
        )
    recon = _drop_repeat_observations(recon)
    if classify_infinity:
        recon = _detect_infinity_points(recon)
    return recon


def colmap_binary_to_rust_sfmr(
    colmap_dir: str | Path,
    image_dir: str | Path,
    metadata: dict,
    classify_infinity: bool = True,
    apply_world_rotation: bool = True,
):
    """Load a COLMAP binary reconstruction as a Rust SfmrReconstruction.

    COLMAP-frame poses and points are converted to the canonical convention on
    the way in (see :func:`_colmap_poses_points_to_canonical`). Pass
    ``apply_world_rotation=False`` for an in-pipeline round trip (D3), which
    applies ``S`` on the camera frames only and leaves the world untouched.

    Each point keeps one observation per image: where a track holds several
    in one image, the one with the lowest reprojection error is kept (see
    :func:`_drop_repeat_observations`). When ``classify_infinity`` is true (the
    default), points whose depth the solve could not pin down are then
    reclassified as points at infinity.
    """
    from .._sfmtool.fileio import read_colmap_binary

    colmap_dir = Path(colmap_dir)
    image_dir = Path(image_dir).absolute()

    data = read_colmap_binary(colmap_dir)
    if len(data["positions_xyz"]) == 0:
        raise RuntimeError("No 3D points found in reconstruction.")

    (
        workspace_dir,
        resolved_names,
        feature_tool_hashes,
        sift_content_hashes,
        thumbnails,
        image_readings,
    ) = _resolve_workspace_and_sift(
        data["image_names"], image_dir, metadata["workspace"]["contents"]
    )

    rig_frame_data = _conjugate_rig_sensor_poses(data.get("rig_frame_data"))

    quaternions_wxyz, translations_xyz, positions_xyz = (
        _colmap_poses_points_to_canonical(
            data["quaternions_wxyz"],
            data["translations_xyz"],
            data["positions_xyz"],
            apply_world_rotation,
        )
    )

    sfmr_dict = _build_sfmr_data_dict(
        cameras=list(data["cameras"]),
        image_names=resolved_names,
        camera_indexes=data["camera_indexes"],
        quaternions_wxyz=quaternions_wxyz,
        translations_xyz=translations_xyz,
        positions_xyzw=finite_positions_xyzw(positions_xyz),
        colors_rgb=data["colors_rgb"],
        # COLMAP's points3D.bin error is the mean of its observation errors,
        # not the RMS the column holds; from_data scores every point again.
        reprojection_errors=np.zeros(len(data["positions_xyz"]), dtype=np.float32),
        track_image_indexes=data["track_image_indexes"],
        track_feature_indexes=data["track_feature_indexes"],
        point_indexes=data["track_point3d_indexes"],
        observation_counts=data["observation_counts"],
        feature_tool_hashes=feature_tool_hashes,
        sift_content_hashes=sift_content_hashes,
        thumbnails=thumbnails,
        metadata=metadata,
        rig_frame_data=rig_frame_data,
        image_readings=image_readings,
    )

    return _finish_import(workspace_dir, sfmr_dict, classify_infinity)


def pycolmap_to_rust_sfmr(
    reconstruction,
    image_dir: str | Path,
    metadata: dict,
    classify_infinity: bool = True,
    apply_world_rotation: bool = True,
):
    """Convert a pycolmap.Reconstruction to a Rust SfmrReconstruction.

    COLMAP-frame poses and points are converted to the canonical convention on
    the way in. Pass ``apply_world_rotation=False`` for an in-pipeline round
    trip (D3), applying ``S`` on the camera frames only (world untouched).

    Each point keeps one observation per image: where a track holds several
    in one image, the one with the lowest reprojection error is kept (see
    :func:`_drop_repeat_observations`). When ``classify_infinity`` is true (the
    default), points whose depth the solve could not pin down are then
    reclassified as points at infinity.

    Each COLMAP camera becomes one camera, and no image gets an intrinsic
    adjustment: a COLMAP reconstruction with one camera per image reads as one
    camera per image. The images are in the image name order
    (`sfmtool.workspace.image_name_order`), whatever their COLMAP IDs.
    """
    image_dir = Path(image_dir).absolute()

    cameras = reconstruction.cameras
    images = reconstruction.images
    points3d = reconstruction.points3D

    if len(points3d) == 0:
        raise RuntimeError("No 3D points found in reconstruction.")

    # Prepare cameras.
    sorted_camera_ids = sorted(cameras.keys())
    cameras_list = [
        pycolmap_camera_to_intrinsics(cameras[cam_id]) for cam_id in sorted_camera_ids
    ]
    camera_id_to_index = {cam_id: idx for idx, cam_id in enumerate(sorted_camera_ids)}

    # Prepare images, in the image name order.
    image_ids = list(images.keys())
    sorted_image_ids = [
        image_ids[i] for i in image_name_order([images[id].name for id in image_ids])
    ]
    image_id_to_index = {img_id: idx for idx, img_id in enumerate(sorted_image_ids)}

    raw_image_names = []
    camera_indexes = []
    quaternions_wxyz = []
    translations_xyz = []

    for img_id in sorted_image_ids:
        image = images[img_id]
        raw_image_names.append(image.name)
        camera_indexes.append(camera_id_to_index[image.camera_id])

        if image.has_pose:
            rigid3d = image.cam_from_world()
            xyzw = rigid3d.rotation.quat
            wxyz = xyzw[[3, 0, 1, 2]]
            quaternions_wxyz.append(wxyz)
            translations_xyz.append(rigid3d.translation)
        else:
            raise RuntimeError(
                f"Image {image.name} has no pose in the COLMAP reconstruction."
            )

    (
        workspace_dir,
        resolved_names,
        feature_tool_hashes,
        sift_content_hashes,
        thumbnails,
        image_readings,
    ) = _resolve_workspace_and_sift(
        raw_image_names, image_dir, metadata["workspace"]["contents"]
    )

    # Prepare 3D points
    sorted_point_ids = sorted(points3d.keys())
    point_id_to_index = {pid: idx for idx, pid in enumerate(sorted_point_ids)}

    point_positions = []
    point_colors = []
    for pid in sorted_point_ids:
        pt = points3d[pid]
        point_positions.append(pt.xyz)
        point_colors.append(pt.color)

    # Prepare tracks
    image_indexes_list = []
    feature_indexes_list = []
    points3d_indexes_list = []
    observation_counts = [0] * len(sorted_point_ids)

    for pid in sorted_point_ids:
        pt = points3d[pid]
        pt_index = point_id_to_index[pid]
        observation_counts[pt_index] = len(pt.track.elements)

        for te in pt.track.elements:
            image_indexes_list.append(image_id_to_index[te.image_id])
            feature_indexes_list.append(te.point2D_idx)
            points3d_indexes_list.append(pt_index)

    # Extract rig/frame data (sensor_from_rig poses are S-conjugated inside
    # _extract_rig_frame_data as part of the COLMAP -> canonical conversion).
    rig_frame_data = _extract_rig_frame_data(
        reconstruction, camera_id_to_index, image_id_to_index
    )

    quaternions_wxyz, translations_xyz, point_positions = (
        _colmap_poses_points_to_canonical(
            np.array(quaternions_wxyz, dtype=np.float64),
            np.array(translations_xyz, dtype=np.float64),
            np.asarray(point_positions, dtype=np.float64),
            apply_world_rotation,
        )
    )

    sfmr_dict = _build_sfmr_data_dict(
        cameras=cameras_list,
        image_names=resolved_names,
        camera_indexes=np.array(camera_indexes, dtype=np.uint32),
        quaternions_wxyz=quaternions_wxyz,
        translations_xyz=translations_xyz,
        positions_xyzw=finite_positions_xyzw(point_positions),
        colors_rgb=np.array(point_colors, dtype=np.uint8),
        # COLMAP's Point3D.error is the mean of its observation errors, not
        # the RMS the column holds; from_data scores every point again.
        reprojection_errors=np.zeros(len(sorted_point_ids), dtype=np.float32),
        track_image_indexes=np.array(image_indexes_list, dtype=np.uint32),
        track_feature_indexes=np.array(feature_indexes_list, dtype=np.uint32),
        point_indexes=np.array(points3d_indexes_list, dtype=np.uint32),
        observation_counts=np.array(observation_counts, dtype=np.uint32),
        feature_tool_hashes=feature_tool_hashes,
        sift_content_hashes=sift_content_hashes,
        thumbnails=thumbnails,
        metadata=metadata,
        rig_frame_data=rig_frame_data,
        image_readings=image_readings,
    )

    return _finish_import(workspace_dir, sfmr_dict, classify_infinity)


def _extract_rig_frame_data(
    reconstruction,
    camera_id_to_index: dict[int, int],
    image_id_to_index: dict[int, int],
) -> dict | None:
    """Extract rig and frame data from a pycolmap.Reconstruction.

    Returns rig_frame_data dict or None if only trivial single-camera rigs.
    """
    rigs = reconstruction.rigs
    frames = reconstruction.frames

    if len(rigs) == 0 or len(frames) == 0:
        return None

    all_trivial = all(len(rig.non_ref_sensors) == 0 for rig in rigs.values())
    if all_trivial:
        return None

    num_images = len(image_id_to_index)

    sorted_rig_ids = sorted(rigs.keys())
    rig_id_to_index = {rig_id: idx for idx, rig_id in enumerate(sorted_rig_ids)}

    rig_defs = []
    all_sensor_camera_indexes = []
    all_sensor_quaternions_wxyz = []
    all_sensor_translations_xyz = []
    global_sensor_offset = 0

    sensor_key_to_global_index: dict[tuple[int, tuple[int, int]], int] = {}

    for rig_id in sorted_rig_ids:
        rig = rigs[rig_id]
        ref_sensor = rig.ref_sensor_id
        non_ref_sensors = rig.non_ref_sensors

        sensors = [ref_sensor]
        sorted_non_ref = sorted(non_ref_sensors.keys(), key=lambda s: s.id)
        sensors.extend(sorted_non_ref)

        sensor_names = []
        for i, sensor in enumerate(sensors):
            sensor_key = (rig_id, (sensor.type.value, sensor.id))
            sensor_key_to_global_index[sensor_key] = global_sensor_offset + i

            if sensor.id not in camera_id_to_index:
                raise ValueError(
                    f"Rig {rig_id} sensor {sensor.id} references unknown camera_id"
                )
            cam_idx = camera_id_to_index[sensor.id]
            all_sensor_camera_indexes.append(cam_idx)

            if sensor == ref_sensor:
                all_sensor_quaternions_wxyz.append([1.0, 0.0, 0.0, 0.0])
                all_sensor_translations_xyz.append([0.0, 0.0, 0.0])
            else:
                pose = non_ref_sensors[sensor]
                xyzw = pose.rotation.quat
                wxyz = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
                all_sensor_quaternions_wxyz.append(wxyz)
                all_sensor_translations_xyz.append(list(pose.translation))

            sensor_names.append(f"sensor{i}")

        rig_defs.append(
            {
                "name": f"rig{rig_id_to_index[rig_id]}",
                "sensor_count": len(sensors),
                "sensor_offset": global_sensor_offset,
                "ref_sensor_name": "sensor0",
                "sensor_names": sensor_names,
            }
        )
        global_sensor_offset += len(sensors)

    total_sensors = global_sensor_offset

    sorted_frame_ids = sorted(frames.keys())
    num_frames = len(sorted_frame_ids)

    rig_indexes = np.zeros(num_frames, dtype=np.uint32)
    image_sensor_indexes = np.zeros(num_images, dtype=np.uint32)
    image_frame_indexes = np.zeros(num_images, dtype=np.uint32)

    for frame_idx, frame_id in enumerate(sorted_frame_ids):
        frame = frames[frame_id]
        rig_id = frame.rig_id
        rig_indexes[frame_idx] = rig_id_to_index[rig_id]

        for data_id in frame.image_ids:
            colmap_image_id = data_id.id
            if colmap_image_id not in image_id_to_index:
                continue

            img_idx = image_id_to_index[colmap_image_id]
            sensor = data_id.sensor_id
            sensor_key = (rig_id, (sensor.type.value, sensor.id))
            if sensor_key not in sensor_key_to_global_index:
                raise ValueError(
                    f"Frame {frame_id} references unknown sensor "
                    f"(rig_id={rig_id}, type={sensor.type.value}, id={sensor.id})"
                )
            global_sensor_idx = sensor_key_to_global_index[sensor_key]

            image_sensor_indexes[img_idx] = global_sensor_idx
            image_frame_indexes[img_idx] = frame_idx

    # sensor_from_rig poses come out of pycolmap in COLMAP convention;
    # _conjugate_rig_sensor_poses S-conjugates them to canonical.
    return _conjugate_rig_sensor_poses(
        {
            "rigs_metadata": {
                "rig_count": len(sorted_rig_ids),
                "sensor_count": total_sensors,
                "rigs": rig_defs,
            },
            "sensor_camera_indexes": np.array(
                all_sensor_camera_indexes, dtype=np.uint32
            ),
            "sensor_quaternions_wxyz": np.array(
                all_sensor_quaternions_wxyz, dtype=np.float64
            ),
            "sensor_translations_xyz": np.array(
                all_sensor_translations_xyz, dtype=np.float64
            ),
            "frames_metadata": {"frame_count": num_frames},
            "rig_indexes": rig_indexes,
            "image_sensor_indexes": image_sensor_indexes,
            "image_frame_indexes": image_frame_indexes,
        }
    )


def _embedded_keypoints_for_colmap(keypoints_xy, track_image_indexes, num_images):
    """Build per-image keypoint arrays and dense feature indices for COLMAP.

    An ``embedded_patches`` reconstruction stores one 2D keypoint per
    observation inline (``keypoints_xy``, parallel to the track arrays) rather
    than in external ``.sift`` files. COLMAP's ``images.bin`` instead wants, per
    image, a list of keypoints plus a feature index per observation into that
    list. This packs each image's observed keypoints contiguously and assigns
    every observation a dense index within its image.

    Returns ``(keypoints_per_image, track_feature_indexes)`` where
    ``keypoints_per_image[i]`` is an ``(k_i, 2)`` float64 array and
    ``track_feature_indexes`` is parallel to ``track_image_indexes``.
    """
    track_image_indexes = np.asarray(track_image_indexes)
    n_obs = len(track_image_indexes)
    counts = np.bincount(track_image_indexes, minlength=num_images)

    # Group observations by image via a stable sort, so each image's keypoints
    # stay in their original (point, image) track order.
    order = np.argsort(track_image_indexes, kind="stable")
    sorted_keypoints = keypoints_xy[order]
    keypoints_per_image = []
    start = 0
    for count in counts:
        end = start + int(count)
        keypoints_per_image.append(sorted_keypoints[start:end].reshape(-1, 2))
        start = end

    # Dense per-image feature index for each observation, mapped back to the
    # original (unsorted) track order.
    group_start = np.zeros(num_images, dtype=np.int64)
    group_start[1:] = np.cumsum(counts)[:-1]
    within_image = np.arange(n_obs) - group_start[track_image_indexes[order]]
    track_feature_indexes = np.empty(n_obs, dtype=np.uint32)
    track_feature_indexes[order] = within_image.astype(np.uint32)

    return keypoints_per_image, track_feature_indexes


def save_colmap_binary(
    recon,
    output_dir: Path,
    max_features: int | None = None,
    apply_world_rotation: bool = True,
):
    """Export a SfmrReconstruction to COLMAP binary format.

    Creates cameras.bin, images.bin, points3D.bin, rigs.bin, and frames.bin
    in the output directory. When the reconstruction has no explicit rig/
    frame data, the Rust writer synthesizes the implicit values from the
    .sfmr spec (one trivial single-sensor rig per camera, one frame per
    image) so rigs.bin and frames.bin are always present.

    COLMAP has no per-image intrinsics, so a camera with a non-zero intrinsic
    adjustment on any of its images is written as one COLMAP camera per image
    of it, each with that image's intrinsics; every other camera is written
    once. A reconstruction whose rig sensor has such a camera is refused with
    ``ValueError``, since a COLMAP rig sensor holds one camera, and so is one
    whose images carry a radial correction or rolling-shutter rates, which no
    COLMAP camera model holds.

    The keypoints of a ``sift_files`` reconstruction are read from its ``.sift``
    files. A missing one raises ``FileNotFoundError``, and one that is not the
    file the reconstruction was built from ``ValueError``, before anything is
    written.

    The canonical poses/points are converted back to COLMAP convention on the
    way out (inverse of the import conversion). Pass
    ``apply_world_rotation=False`` for an in-pipeline round trip (D3), applying
    ``S`` on the camera frames only and leaving the world untouched.

    Args:
        recon: SfmrReconstruction object to export
        output_dir: Directory to write COLMAP binary files
        max_features: Maximum features to export per image (None = all features)
        apply_world_rotation: Apply the ``W^-1`` world rotation (external
            export). False for an S-only in-pipeline round trip.
    """
    from .._sfmtool.fileio import write_colmap_binary

    recon = materialize_infinity_for_export(recon, "COLMAP binary export")

    cameras, camera_indexes, camera_map = _colmap_cameras(recon)
    # sensor_from_rig poses convert with a plain S-conjugation (involutive).
    rig_frame_data = _conjugate_rig_sensor_poses(
        _colmap_rig_frame_data(recon.rig_frame_data, camera_map)
    )

    output_dir = Path(output_dir)

    # Get track arrays
    track_image_indexes = recon.track_image_indexes
    track_point3d_indexes = recon.track_point_indexes

    if recon.feature_source == "embedded_patches":
        # An embedded_patches reconstruction carries its 2D keypoints inline
        # (one per observation), with no external .sift files to read. Build
        # per-image keypoint arrays from the inline observations and give each
        # observation a dense per-image feature index so COLMAP's images.bin can
        # reference it. These synthetic indices are internal to this export.
        keypoints_per_image, track_feature_indexes = _embedded_keypoints_for_colmap(
            np.asarray(recon.keypoints_xy, dtype=np.float64),
            track_image_indexes,
            len(recon.image_names),
        )
    else:
        # Read keypoints from the .sift files the feature indexes refer to
        keypoints_per_image = []
        for sift_path in checked_sift_paths(recon):
            with SiftFile(sift_path) as reader:
                positions = reader.read_positions(count=max_features)
            keypoints_per_image.append(np.asarray(positions, dtype=np.float64))
        track_feature_indexes = recon.track_feature_indexes
    positions_xyz = recon.positions
    colors_rgb = recon.colors
    reprojection_errors = recon.rms_reprojection_errors

    if max_features is not None:
        keypoint_counts = np.array(
            [len(kps) for kps in keypoints_per_image], dtype=np.uint32
        )
        per_obs_limit = keypoint_counts[track_image_indexes]
        obs_mask = track_feature_indexes < per_obs_limit
        track_image_indexes = track_image_indexes[obs_mask]
        track_feature_indexes = track_feature_indexes[obs_mask]
        track_point3d_indexes = track_point3d_indexes[obs_mask]

        point_obs_counts = np.bincount(
            track_point3d_indexes, minlength=len(positions_xyz)
        )
        surviving_point_ids = np.where(point_obs_counts >= 2)[0]
        obs_point_mask = point_obs_counts[track_point3d_indexes] >= 2
        track_image_indexes = track_image_indexes[obs_point_mask]
        track_feature_indexes = track_feature_indexes[obs_point_mask]
        track_point3d_indexes = track_point3d_indexes[obs_point_mask]
        if len(surviving_point_ids) < len(positions_xyz):
            old_to_new = np.full(len(positions_xyz), -1, dtype=np.int64)
            old_to_new[surviving_point_ids] = np.arange(len(surviving_point_ids))
            positions_xyz = positions_xyz[surviving_point_ids]
            colors_rgb = colors_rgb[surviving_point_ids]
            reprojection_errors = reprojection_errors[surviving_point_ids]
            track_point3d_indexes = old_to_new[track_point3d_indexes].astype(np.uint32)

    quaternions_wxyz, translations_xyz, positions_xyz = (
        _canonical_poses_points_to_colmap(
            recon.quaternions_wxyz,
            recon.translations,
            positions_xyz,
            apply_world_rotation,
        )
    )

    data = {
        "cameras": cameras,
        "image_names": recon.image_names,
        "camera_indexes": camera_indexes,
        "quaternions_wxyz": quaternions_wxyz,
        "translations_xyz": translations_xyz,
        "positions_xyz": positions_xyz,
        "colors_rgb": colors_rgb,
        "reprojection_errors": reprojection_errors,
        "track_image_indexes": track_image_indexes,
        "track_feature_indexes": track_feature_indexes,
        "track_point3d_indexes": track_point3d_indexes,
        "keypoints_per_image": keypoints_per_image,
    }

    if rig_frame_data is not None:
        data["rig_frame_data"] = rig_frame_data

    num_cameras = len(cameras)
    num_images = len(recon.image_names)
    num_points = len(positions_xyz)

    print(
        f"Writing {num_cameras} cameras, {num_images} images, {num_points} 3D points..."
    )
    write_colmap_binary(output_dir, data)

    print("\nExport complete!")
    print(f"Output directory: {output_dir}")
    print(f"  - cameras.bin: {num_cameras} cameras")
    print(f"  - images.bin: {num_images} images")
    print(f"  - points3D.bin: {num_points} points")
    print("  - rigs.bin")
    print("  - frames.bin")
