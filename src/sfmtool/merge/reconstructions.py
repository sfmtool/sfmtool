# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Merge multiple aligned SfM reconstructions into a single reconstruction."""

import time
from pathlib import Path

import click
import numpy as np

from .correspondences import find_point_correspondences
from .pose_refinement import refine_camera_poses
from .._sfmtool.reconstruction import SfmrReconstruction
from .._workspace import require_version_2_workspace


# What a merge prints when an input other than the first holds a fitted
# colour model.
COLOUR_MODEL_NOTE = (
    "  Colour model: kept from the first reconstruction only. The images the "
    "other reconstructions bring are not calibrated, whatever colour records "
    "they had."
)


def merge_reconstructions(
    reconstructions: list[SfmrReconstruction],
    merge_percentile: float = 95.0,
    input_names: list[str] | None = None,
) -> SfmrReconstruction:
    """Merge multiple aligned reconstructions into one.

    The inputs are checked before any step runs or prints (``_check_inputs``
    lists the checks), and an input the merge cannot take raises
    ``ValueError``, or ``Version1WorkspaceError`` for a version 1 workspace,
    naming it.

    Args:
        reconstructions: List of SfmrReconstruction objects to merge (must be aligned)
        merge_percentile: Percentile of correspondence distances to use as threshold
        input_names: A name for each input, such as its file name, that the
            errors use beside its number; ``None`` names the inputs by number.

    Returns:
        Merged SfmrReconstruction object
    """
    labels = _input_labels(reconstructions, input_names)
    feature_prefix_dir, camera_merge = _check_inputs(reconstructions, labels)

    click.echo(f"\nMerging {len(reconstructions)} reconstructions...")
    click.echo("=" * 70)

    # [1/7] Build image-to-camera mapping
    click.echo("\n[1/7] Building image-to-camera mapping...")
    step_start = time.perf_counter()
    image_name_to_camera = {}
    # The list getters build a new list on every read, so read each once.
    first_camera_indexes = reconstructions[0].camera_indexes
    first_cameras = reconstructions[0].cameras
    for img_idx, img_name in enumerate(reconstructions[0].image_names):
        img_key = Path(img_name).as_posix()
        # The shared camera: this step counts the cameras, not the lenses.
        cam_idx = first_camera_indexes[img_idx]
        camera = first_cameras[cam_idx]
        image_name_to_camera[img_key] = camera
    unique_cameras = set(_camera_to_tuple(cam) for cam in image_name_to_camera.values())
    click.echo(f"  Reference cameras from first reconstruction: {len(unique_cameras)}")
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # [2/7] Merge cameras
    click.echo("\n[2/7] Merging cameras...")
    step_start = time.perf_counter()
    # `_check_inputs` merged the cameras, to check the rigs' sensors on them.
    merged_cameras, merged_flags, merged_scanlines, camera_mapping = camera_merge
    click.echo(f"  Merged cameras: {len(merged_cameras)}")
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # [3/7] Merge images
    click.echo("\n[3/7] Merging images...")
    step_start = time.perf_counter()
    merged_images, image_mapping = _merge_images(reconstructions, camera_mapping)
    click.echo(f"  Total unique images: {len(merged_images['names'])}")
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # [4/7] Find corresponding 3D points
    click.echo("\n[4/7] Finding corresponding 3D points...")
    step_start = time.perf_counter()
    point_correspondences = find_point_correspondences(
        reconstructions, image_mapping, merge_percentile
    )
    click.echo(f"  Found {len(point_correspondences)} point correspondence groups")
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # [5/7] Merge 3D points and tracks
    click.echo("\n[5/7] Merging 3D points and tracks...")
    step_start = time.perf_counter()
    from .._sfmtool.analysis import (
        merge_measurements as _rust_merge_measurements,
        merge_points_and_tracks as _rust_merge_points_and_tracks,
    )

    merge_result = _rust_merge_points_and_tracks(
        reconstructions, point_correspondences, image_mapping
    )
    merged_points = {
        "positions_xyzw": merge_result["positions_xyzw"],
        "colors": merge_result["colors"],
        "errors": merge_result["errors"],
        "normals_xyz": merge_result["normals_xyz"],
        "normal_confidence": merge_result["normal_confidence"],
    }
    merged_tracks = {
        "image_indexes": merge_result["image_indexes"],
        "feature_indexes": merge_result["feature_indexes"],
        "point_indexes": merge_result["point_indexes"],
    }
    click.echo(f"  Merged 3D points: {len(merged_points['positions_xyzw'])}")
    click.echo(f"  Total observations: {len(merged_tracks['image_indexes'])}")
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # Get workspace info from first reconstruction
    workspace_dir = reconstructions[0].workspace_dir

    # [6/7] Refine camera poses
    click.echo("\n[6/7] Refining camera poses...")
    step_start = time.perf_counter()
    merged_images = refine_camera_poses(
        merged_images=merged_images,
        merged_cameras=merged_cameras,
        merged_scanlines=merged_scanlines,
        merged_points=merged_points,
        merged_tracks=merged_tracks,
        workspace_dir=workspace_dir,
        feature_prefix_dir=feature_prefix_dir,
    )
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    # [7/7] Create merged reconstruction
    click.echo("\n[7/7] Creating merged reconstruction...")
    step_start = time.perf_counter()
    merged_measurements = _rust_merge_measurements(reconstructions, image_mapping)
    result = _create_merged_reconstruction(
        cameras=merged_cameras,
        per_image_adjustments=merged_flags,
        rolling_shutter_scanlines=merged_scanlines,
        images=merged_images,
        points=merged_points,
        tracks=merged_tracks,
        measurements=merged_measurements["measurements"],
        source_reconstructions=reconstructions,
        camera_mapping=camera_mapping,
    )
    # A merged point's track joins the tracks of its sources and the poses were
    # refined, so the average of the sources' errors is not its error. Score
    # every point again on the merged tracks and poses.
    result.recompute_point_errors()
    # The result is built on the first reconstruction, so it keeps that
    # one's colour model. A colour model another input holds is not combined
    # with it: say so, since that input's calibration is not in the output.
    if any(not recon.colour_model_is_identity for recon in reconstructions[1:]):
        click.echo(COLOUR_MODEL_NOTE)
    _report_measurements(result, merged_measurements, reconstructions, labels)
    _report_world_space_unit(reconstructions, labels)
    click.echo(f"  Completed in {time.perf_counter() - step_start:.2f}s")

    click.echo("\n" + "=" * 70)
    click.echo("Merge complete!")

    return result


def _report_measurements(result, merged_measurements, reconstructions, labels) -> None:
    """Print how many distance measurements the merge holds and which rows of
    the inputs it leaves out; nothing when no input has a measurement."""
    total = result.distance_measurement_count
    if total == 0:
        return
    from_first = reconstructions[0].distance_measurement_count
    click.echo(
        f"  Distance measurements: {total} ({from_first} from the first "
        f"reconstruction, {total - from_first} from the others)"
    )
    repeated = merged_measurements["repeated"]
    if repeated:
        click.echo(f"    Left out {repeated} that an earlier reconstruction also holds")
    conflicts = merged_measurements["conflicts"]
    if conflicts:
        click.echo(
            f"    Left out {len(conflicts)} for which an earlier reconstruction "
            "states another length between the same two pixels:"
        )
    for c in conflicts:
        click.echo(
            f'      "{c["label"]}" is {c["distance"]:.7g} {c["unit"]} in '
            f"{labels[c['reconstruction_index']]}; kept "
            f'"{c["kept_label"]}", {c["kept_distance"]:.7g} {c["kept_unit"]}, of '
            f"{labels[c['kept_reconstruction_index']]}"
        )


def _report_world_space_unit(reconstructions, labels) -> None:
    """Print a note when an input declares another world-space unit than the
    first input, whose unit, or lack of one, the merge keeps."""
    kept = reconstructions[0].world_space_unit
    others = [
        f"{label} declares {recon.world_space_unit}"
        for label, recon in zip(labels[1:], reconstructions[1:])
        if recon.world_space_unit not in (None, kept)
    ]
    if others:
        click.echo(
            f"  World-space unit: {kept or 'none'}, as in the first "
            f"reconstruction, but {_join(others)}. The merge scales nothing, so "
            "check that the reconstructions are aligned and which unit is right."
        )


def _input_labels(
    reconstructions: list[SfmrReconstruction], input_names: list[str] | None
) -> list[str]:
    """How the messages name each input: its number, and its name when
    ``input_names`` is given. Raises ``ValueError`` when ``input_names`` does
    not name each input."""
    if input_names is None:
        return [f"input {i + 1}" for i in range(len(reconstructions))]
    if len(input_names) != len(reconstructions):
        raise ValueError(
            f"Got {len(input_names)} input names for {len(reconstructions)} "
            "reconstructions"
        )
    return [f"input {i + 1} ({name})" for i, name in enumerate(input_names)]


def _check_inputs(
    reconstructions: list[SfmrReconstruction],
    labels: list[str],
) -> tuple[str, tuple]:
    """Refuse inputs the merge cannot take, before any step runs.

    Raises ``ValueError`` naming the inputs by ``labels`` when there are
    fewer than two; when an input is not a ``sift_files`` reconstruction; when the inputs record different feature
    folders; when two cameras that took the same image vary different
    parameters per image or have different ``rolling_shutter_scanlines``
    settings; or when some inputs have rig frames and others do not, or an
    input's rig frames do not fit the reference's rigs (``_check_rigs``).
    Raises ``Version1WorkspaceError`` when the first input's workspace is
    version 1. Returns the feature folder the inputs record and the merged
    cameras (``_merge_cameras``), which the rig check reads.
    """
    if len(reconstructions) < 2:
        raise ValueError("Need at least 2 reconstructions to merge")

    # Observations are matched and combined by feature index, and the poses
    # are refined from the keypoints in the .sift files, so every input must
    # be a sift_files reconstruction. An embedded_patches one stores each
    # observation's keypoint inline and has no feature indexes.
    embedded = [
        label
        for label, r in zip(labels, reconstructions)
        if r.feature_source != "sift_files"
    ]
    if embedded:
        one = len(embedded) == 1
        kind = (
            "is an embedded_patches reconstruction"
            if one
            else "are embedded_patches reconstructions"
        )
        raise ValueError(
            f"{_capitalized(_join(embedded))} {kind}. An embedded_patches "
            "reconstruction stores each observation's keypoint in the file and "
            "has no feature indexes, and sfm merge matches and combines "
            "observations by feature index and refines the poses from the "
            ".sift files, so every input must be a sift_files reconstruction. "
            "No command turns an embedded_patches reconstruction back into a "
            "sift_files one: merge the sift_files reconstructions "
            f"{'it was' if one else 'they were'} made from, if you have them, "
            "and convert the result with 'sfm xform --to-embedded-patches'."
        )

    # The merged reconstruction records one feature folder, so every input
    # must record the same one. A folder records the features as they were
    # extracted, not the workspace's current folder, which `sfm ws init --force`
    # moves.
    feature_folders = [_feature_prefix_dir(r) for r in reconstructions]
    if len(set(feature_folders)) > 1:
        listed = ", ".join(
            f"{label}: {folder}" for label, folder in zip(labels, feature_folders)
        )
        raise ValueError(
            "The reconstructions were made from different feature folders "
            f"({listed}), so their feature indexes do not refer to the same "
            "features. Solve them from the same features to merge them."
        )

    # The merged reconstruction keeps the rig definitions of the first input
    # that has them, and each image keeps its rig and sensor indexes into
    # them; `_check_rigs` checks those once the cameras are merged.
    rig_frame_data = [r.rig_frame_data for r in reconstructions]
    with_rigs = [i for i, rfd in enumerate(rig_frame_data) if rfd is not None]
    if with_rigs and len(with_rigs) < len(reconstructions):
        without = [i for i, rfd in enumerate(rig_frame_data) if rfd is None]
        raise ValueError(
            f"{_capitalized(_join([labels[i] for i in with_rigs]))} "
            f"{'has' if len(with_rigs) == 1 else 'have'} rig frames and "
            f"{_join([labels[i] for i in without])} "
            f"{'has' if len(without) == 1 else 'have'} none. sfm merge needs "
            "rig frames in every input or in none."
        )
    # Two cameras that took the same image become one, so they must vary the
    # same parameters per image and have the same scanlines setting.
    flags = [r.per_image_adjustments for r in reconstructions]
    scanlines = [r.rolling_shutter_scanlines for r in reconstructions]
    for img_name, camera_ids in _image_to_cameras(reconstructions).items():
        first_recon, first_cam = camera_ids[0]
        for recon_idx, cam_idx in camera_ids[1:]:
            if flags[recon_idx][cam_idx] != flags[first_recon][first_cam]:
                raise ValueError(
                    _flags_differ_message(
                        img_name,
                        (labels[first_recon], first_cam, flags[first_recon][first_cam]),
                        (labels[recon_idx], cam_idx, flags[recon_idx][cam_idx]),
                    )
                )
            if scanlines[recon_idx][cam_idx] != scanlines[first_recon][first_cam]:
                raise ValueError(
                    _scanlines_differ_message(
                        img_name,
                        (
                            labels[first_recon],
                            first_cam,
                            scanlines[first_recon][first_cam],
                        ),
                        (labels[recon_idx], cam_idx, scanlines[recon_idx][cam_idx]),
                    )
                )

    camera_merge = _merge_cameras(reconstructions)
    if with_rigs:
        _check_rigs(reconstructions, rig_frame_data, labels, camera_merge[3])

    # The poses are refined from the .sift files in the first input's
    # workspace, which must be version 2.
    require_version_2_workspace(reconstructions[0].workspace_dir)
    return feature_folders[0], camera_merge


def _check_rigs(reconstructions, rig_frame_data, labels, camera_mapping) -> None:
    """Refuse rig frames the merged reconstruction cannot keep.

    The merged reconstruction keeps the rigs, sensors and sensor cameras of
    the reference, the first input (every input has rig frames), and each
    image keeps its frame's rig index and its sensor index. So each rig an
    input's images use must exist in the reference with the same sensor
    count and sensor offset, and each image's camera must merge into the same
    camera as the reference's camera for its sensor. Which sensor is a rig's
    reference sensor is not compared: an image's sensor index counts over all
    sensors whatever the reference sensor, which only sets how the sensor
    poses are expressed, and the merge takes those from the reference input
    while each image keeps its own pose. Raises ``ValueError`` naming the
    input and the rig or image otherwise.
    """
    reference = f"{labels[0]}, the first input with rigs, whose rigs the merge keeps"
    ref_rigs = rig_frame_data[0]["rigs_metadata"]["rigs"]
    ref_sensor_cameras = rig_frame_data[0]["sensor_camera_indexes"]
    for i, (recon, rfd) in enumerate(zip(reconstructions, rig_frame_data)):
        rigs = rfd["rigs_metadata"]["rigs"]
        frame_rigs = np.asarray(rfd["rig_indexes"], dtype=np.int64)
        image_frames = np.asarray(rfd["image_frame_indexes"], dtype=np.int64)
        for r in np.unique(frame_rigs[image_frames]).tolist():
            if r >= len(ref_rigs):
                raise ValueError(
                    f"{_capitalized(labels[i])} has images in rig {r}, and "
                    f"{reference}, defines {_count(len(ref_rigs), 'rig')}. "
                    "Each image keeps its rig index, so every rig an input uses "
                    "must be one of the reference's."
                )
            if _rig_layout(rigs[r]) != _rig_layout(ref_rigs[r]):
                raise ValueError(
                    f"Rig {r} of {labels[i]} {_describe_rig(rigs[r])}, and rig "
                    f"{r} of {reference}, {_describe_rig(ref_rigs[r])}. Each "
                    "image keeps its rig and sensor indexes, so every rig an "
                    "input uses must have the same sensors as the reference's."
                )
        names = recon.image_names
        camera_indexes = recon.camera_indexes
        image_sensors = np.asarray(rfd["image_sensor_indexes"]).tolist()
        for j, sensor in enumerate(image_sensors):
            merged = camera_mapping[i][int(camera_indexes[j])]
            expected = camera_mapping[0][int(ref_sensor_cameras[sensor])]
            if merged != expected:
                raise ValueError(
                    f"Image {names[j]} of {labels[i]} was taken by sensor "
                    f"{sensor} through a camera that merges into camera "
                    f"{merged}, and sensor {sensor} of {reference}, is on a "
                    f"camera that merges into camera {expected}. The merged "
                    "reconstruction keeps the reference's camera for each "
                    "sensor, so an image's camera must merge into it."
                )


def _rig_layout(rig: dict) -> tuple[int, int]:
    """Which sensor indexes a rig covers: its sensor count and its sensor
    offset."""
    return rig["sensor_count"], rig["sensor_offset"]


def _count(n: int, noun: str) -> str:
    """``1 rig``, ``2 rigs``."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _describe_rig(rig: dict) -> str:
    """A rig's layout (``_rig_layout``) in words."""
    count, offset = _rig_layout(rig)
    return f"has {_count(count, 'sensor')} from sensor index {offset}"


def _join(labels: list[str]) -> str:
    """``a``, ``a and b`` or ``a, b and c``."""
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} and {labels[-1]}"


def _capitalized(text: str) -> str:
    """``text`` with its first letter in upper case, to open a sentence."""
    return text[:1].upper() + text[1:]


def _image_to_cameras(
    reconstructions: list[SfmrReconstruction],
) -> dict[str, list[tuple[int, int]]]:
    """Each image name, as a POSIX path, mapped to the ``(reconstruction,
    camera)`` of each input that holds it, in input order."""
    image_to_cameras = {}
    for recon_idx, recon in enumerate(reconstructions):
        camera_indexes = recon.camera_indexes
        for img_idx, img_name in enumerate(recon.image_names):
            img_key = Path(img_name).as_posix()
            image_to_cameras.setdefault(img_key, []).append(
                (recon_idx, camera_indexes[img_idx])
            )
    return image_to_cameras


def _merge_cameras(
    reconstructions: list[SfmrReconstruction],
) -> tuple[list, list[list[str]], list[str | None], list[dict[int, int]]]:
    """Merge cameras from all reconstructions using union-find.

    Two cameras that took the same image become one. ``_check_inputs`` has
    refused cameras that would become one but vary different parameters per
    image (their `per_image_adjustments`) or have different
    `rolling_shutter_scanlines` settings, since the merged camera's images
    keep their intrinsic adjustments and its rolling-shutter rates are read on
    that setting. Returns the merged cameras, their `per_image_adjustments`, their
    `rolling_shutter_scanlines`, and each reconstruction's camera mapping.
    """
    flags = [recon.per_image_adjustments for recon in reconstructions]
    scanlines = [recon.rolling_shutter_scanlines for recon in reconstructions]
    cameras = [recon.cameras for recon in reconstructions]
    union_find_data = {}

    def find(cam):
        if cam not in union_find_data:
            union_find_data[cam] = cam
        if union_find_data[cam] != cam:
            union_find_data[cam] = find(union_find_data[cam])
        return union_find_data[cam]

    def union(cam1, cam2):
        root1 = find(cam1)
        root2 = find(cam2)
        if root1 != root2:
            if root1[0] < root2[0]:
                union_find_data[root2] = root1
            else:
                union_find_data[root1] = root2

    # Union cameras that share images
    for camera_ids in _image_to_cameras(reconstructions).values():
        for camera_id in camera_ids[1:]:
            union(camera_ids[0], camera_id)

    # Build merged camera list
    root_to_merged_idx = {}
    merged_cameras = []
    merged_flags = []
    merged_scanlines = []

    for recon_idx in range(len(reconstructions)):
        for cam_idx in range(len(cameras[recon_idx])):
            camera_id = (recon_idx, cam_idx)
            root = find(camera_id)

            if root not in root_to_merged_idx:
                root_recon_idx, root_cam_idx = root
                camera = cameras[root_recon_idx][root_cam_idx]
                root_to_merged_idx[root] = len(merged_cameras)
                merged_cameras.append(camera)
                merged_flags.append(list(flags[root_recon_idx][root_cam_idx]))
                merged_scanlines.append(scanlines[root_recon_idx][root_cam_idx])

    # Build camera mapping for each reconstruction
    camera_mapping = []
    for recon_idx in range(len(reconstructions)):
        mapping = {}
        for cam_idx in range(len(cameras[recon_idx])):
            camera_id = (recon_idx, cam_idx)
            root = find(camera_id)
            mapping[cam_idx] = root_to_merged_idx[root]
        camera_mapping.append(mapping)

    return merged_cameras, merged_flags, merged_scanlines, camera_mapping


def _flags_differ_message(img_name: str, first: tuple, other: tuple) -> str:
    """Why two cameras that took image `img_name` cannot become one: each of
    `first` and `other` is `(input label, camera, per_image_adjustments)`."""

    def varies(names):
        return " and ".join(names) if names else "nothing"

    (r1, c1, f1), (r2, c2, f2) = first, other
    return (
        f"Image {img_name} was taken through camera {c1} of {r1}, "
        f"which varies {varies(f1)} per image, and camera {c2} of "
        f"{r2}, which varies {varies(f2)} per image. The merge makes two cameras "
        "one only when they vary the same parameters per image."
    )


def _scanlines_differ_message(img_name: str, first: tuple, other: tuple) -> str:
    """Why two cameras that took image `img_name` cannot become one: each of
    `first` and `other` is `(input label, camera, rolling_shutter_scanlines)`."""

    def setting(value):
        return "no" if value is None else value

    (r1, c1, s1), (r2, c2, s2) = first, other
    return (
        f"Image {img_name} was taken through camera {c1} of {r1}, "
        f"which has {setting(s1)} rolling_shutter_scanlines setting, and camera "
        f"{c2} of {r2}, which has {setting(s2)} setting. The merge "
        "makes two cameras one only when they have the same scanlines setting."
    )


def _camera_to_tuple(cam) -> tuple:
    """Convert CameraIntrinsics to hashable tuple for exact deduplication."""
    params_tuple = tuple((k, float(v)) for k, v in sorted(cam.parameters.items()))
    return (cam.model, cam.width, cam.height, params_tuple)


def _merge_images(
    reconstructions: list[SfmrReconstruction],
    camera_mapping: list[dict[int, int]],
) -> tuple[dict, dict[str, list[tuple[int, int]]]]:
    """Merge images from all reconstructions.

    For overlapping images (same relative path), uses the first occurrence's
    pose and intrinsic adjustment (all four parts of it), and its image
    readings when that input recorded them through the merged conversion: the
    first input's ``image_to_gray`` that records one. The readings are passed
    on only when every merged image has a row under that conversion; otherwise
    the merged reconstruction keeps the first input's rows by name and its
    save gathers the others from the ``.sift`` files or the photographs.
    """
    merged_names = []
    merged_camera_indexes = []
    merged_focal_adjustments = []
    merged_principal_point_adjustments = []
    merged_radial_bspline_adjustments = []
    merged_rolling_shutter_rates = []
    merged_quaternions = []
    merged_translations = []
    merged_feature_tool_hashes = []
    merged_sift_hashes = []
    merged_thumbnails = []
    # Rows computed through another conversion do not compare with these, so
    # they are left for the save to gather again.
    image_to_gray = next(
        (r.image_to_gray for r in reconstructions if r.image_to_gray is not None),
        None,
    )
    merged_sharpness: list[float] | None = [] if image_to_gray is not None else None
    merged_tensors: list[np.ndarray] = []

    # Rig frame data per-image arrays
    merged_image_sensor_indexes = []
    merged_image_frame_indexes = []
    # Frame deduplication: (recon_idx, old_frame_idx) -> merged_frame_idx
    frame_key_to_merged_idx = {}
    merged_rig_indexes = []

    has_rig_data = any(r.rig_frame_data is not None for r in reconstructions)
    # The merged column is whole or absent: it exists only when every input
    # carries one, and is never synthesised for an input that does not.
    has_thumbnails = all(r.thumbnails_y_x_rgb is not None for r in reconstructions)
    if not has_thumbnails:
        click.echo(
            "  Not every input carries thumbnails, so the merged reconstruction "
            "has none (`sfm xform --add-thumbnails` builds them)"
        )

    image_mapping = {}
    name_to_merged_idx = {}

    for recon_idx, recon in enumerate(reconstructions):
        rfd = recon.rig_frame_data if has_rig_data else None
        # Cache array properties to avoid repeated Rust->numpy allocations
        r_names = recon.image_names
        r_cam_idxs = recon.camera_indexes
        r_quats = recon.quaternions_wxyz
        r_trans = recon.translations
        r_ft_hashes = recon.feature_tool_hashes
        r_sift_hashes = recon.sift_content_hashes
        r_thumbs = recon.thumbnails_y_x_rgb
        r_focal = recon.focal_adjustments
        r_principal_point = recon.principal_point_adjustments_xy
        r_radial = recon.radial_bspline_adjustments
        r_rates = recon.rolling_shutter_rates_xyz
        same_conversion = image_to_gray is not None and recon.image_to_gray == (
            image_to_gray
        )
        r_sharpness = recon.sharpness if same_conversion else None
        r_tensors = (
            recon.gradient_structure_tensors_xx_yy_xy if same_conversion else None
        )
        for old_idx, img_name in enumerate(r_names):
            img_key = Path(img_name).as_posix()

            if img_key in name_to_merged_idx:
                image_mapping[img_key].append((recon_idx, old_idx))
            else:
                merged_idx = len(merged_names)
                name_to_merged_idx[img_key] = merged_idx
                image_mapping[img_key] = [(recon_idx, old_idx)]

                old_cam_idx = r_cam_idxs[old_idx]
                new_cam_idx = camera_mapping[recon_idx][old_cam_idx]

                merged_names.append(img_name)
                merged_camera_indexes.append(new_cam_idx)
                merged_quaternions.append(r_quats[old_idx])
                merged_translations.append(r_trans[old_idx])
                merged_focal_adjustments.append(
                    0.0 if r_focal is None else r_focal[old_idx]
                )
                merged_principal_point_adjustments.append(
                    (0.0, 0.0)
                    if r_principal_point is None
                    else r_principal_point[old_idx]
                )
                merged_radial_bspline_adjustments.append(
                    (0.0, 0.0) if r_radial is None else r_radial[old_idx]
                )
                merged_rolling_shutter_rates.append(
                    (0.0, 0.0, 0.0) if r_rates is None else r_rates[old_idx]
                )
                merged_feature_tool_hashes.append(r_ft_hashes[old_idx])
                merged_sift_hashes.append(r_sift_hashes[old_idx])
                if has_thumbnails:
                    merged_thumbnails.append(r_thumbs[old_idx])
                if merged_sharpness is not None:
                    if r_sharpness is None:
                        merged_sharpness = None
                    else:
                        merged_sharpness.append(r_sharpness[old_idx])
                        merged_tensors.append(r_tensors[old_idx])

                if rfd is not None:
                    merged_image_sensor_indexes.append(
                        rfd["image_sensor_indexes"][old_idx]
                    )
                    old_frame_idx = int(rfd["image_frame_indexes"][old_idx])
                    frame_key = (recon_idx, old_frame_idx)
                    if frame_key not in frame_key_to_merged_idx:
                        new_frame_idx = len(merged_rig_indexes)
                        frame_key_to_merged_idx[frame_key] = new_frame_idx
                        merged_rig_indexes.append(rfd["rig_indexes"][old_frame_idx])
                    merged_image_frame_indexes.append(
                        frame_key_to_merged_idx[frame_key]
                    )

    merged_images = {
        "names": merged_names,
        "camera_indexes": np.array(merged_camera_indexes, dtype=np.int32),
        "quaternions_wxyz": np.array(merged_quaternions),
        "translations": np.array(merged_translations),
        "focal_adjustments": np.array(merged_focal_adjustments, dtype=np.float64),
        "principal_point_adjustments_xy": np.array(
            merged_principal_point_adjustments, dtype=np.float64
        ).reshape(-1, 2),
        "radial_bspline_adjustments": np.array(
            merged_radial_bspline_adjustments, dtype=np.float64
        ).reshape(-1, 2),
        "rolling_shutter_rates_xyz": np.array(
            merged_rolling_shutter_rates, dtype=np.float64
        ).reshape(-1, 3),
        "feature_tool_hashes": merged_feature_tool_hashes,
        "sift_hashes": merged_sift_hashes,
        "thumbnails_y_x_rgb": (
            np.array(merged_thumbnails, dtype=np.uint8) if has_thumbnails else None
        ),
        "image_readings": (
            None
            if merged_sharpness is None
            else {
                "image_to_gray": image_to_gray,
                "sharpness": np.array(merged_sharpness, dtype=np.float32),
                "gradient_structure_tensors_xx_yy_xy": np.array(
                    merged_tensors, dtype=np.float32
                ).reshape(-1, 3),
            }
        ),
    }

    if has_rig_data:
        merged_images["image_sensor_indexes"] = np.array(
            merged_image_sensor_indexes, dtype=np.uint32
        )
        merged_images["image_frame_indexes"] = np.array(
            merged_image_frame_indexes, dtype=np.uint32
        )
        merged_images["rig_indexes"] = np.array(merged_rig_indexes, dtype=np.uint32)

    return merged_images, image_mapping


def _feature_prefix_dir(recon: SfmrReconstruction) -> str:
    """The feature folder a reconstruction records."""
    return recon.source_metadata["workspace"]["contents"]["feature_prefix_dir"]


def _create_merged_reconstruction(
    cameras,
    per_image_adjustments,
    rolling_shutter_scanlines,
    images,
    points,
    tracks,
    measurements,
    source_reconstructions,
    camera_mapping,
) -> SfmrReconstruction:
    """Create a SfmrReconstruction from merged data."""
    first_recon = source_reconstructions[0]

    observation_counts = np.bincount(
        tracks["point_indexes"], minlength=len(points["positions_xyzw"])
    ).astype(np.uint32)

    # Build merged rig_frame_data if source reconstructions have it
    rig_frame_data = _merge_rig_frame_data(
        images, source_reconstructions, camera_mapping
    )

    extra = {}
    readings = _merged_readings(source_reconstructions, images["names"], tracks)
    if readings is not None:
        extra["observation_readings"] = readings
    if images["image_readings"] is not None:
        extra.update(images["image_readings"])

    return first_recon.clone_with_changes(
        **extra,
        cameras=cameras,
        camera_indexes=np.ascontiguousarray(images["camera_indexes"], dtype=np.uint32),
        image_names=images["names"],
        per_image_adjustments=per_image_adjustments,
        focal_adjustments=np.ascontiguousarray(
            images["focal_adjustments"], dtype=np.float64
        ),
        principal_point_adjustments_xy=np.ascontiguousarray(
            images["principal_point_adjustments_xy"], dtype=np.float64
        ),
        radial_bspline_adjustments=np.ascontiguousarray(
            images["radial_bspline_adjustments"], dtype=np.float64
        ),
        rolling_shutter_rates_xyz=np.ascontiguousarray(
            images["rolling_shutter_rates_xyz"], dtype=np.float64
        ),
        rolling_shutter_scanlines=rolling_shutter_scanlines,
        quaternions_wxyz=np.ascontiguousarray(
            images["quaternions_wxyz"], dtype=np.float64
        ),
        translations=np.ascontiguousarray(images["translations"], dtype=np.float64),
        feature_tool_hashes=images["feature_tool_hashes"],
        sift_content_hashes=images["sift_hashes"],
        thumbnails_y_x_rgb=(
            None
            if images["thumbnails_y_x_rgb"] is None
            else np.ascontiguousarray(images["thumbnails_y_x_rgb"], dtype=np.uint8)
        ),
        positions=np.ascontiguousarray(points["positions_xyzw"], dtype=np.float64),
        # The merge renumbers the points, so none of them is the first input's
        # point of the same index, even where the two counts are equal.
        source_point_indexes=np.full(len(points["positions_xyzw"]), -1, dtype=np.int64),
        normals=points["normals_xyz"],
        normal_confidence=points["normal_confidence"],
        # The first input's other per-point columns, and its observations'
        # confidences, are for its own points and tracks, so none is kept.
        # Without patch frames there are no reference observations, no patch
        # surface and no view-direction terms either.
        patches=None,
        point_constraints=None,
        constraint_distances=None,
        constraint_reference_images=None,
        observation_confidence=None,
        colors=np.ascontiguousarray(points["colors"], dtype=np.uint8),
        rms_reprojection_errors=np.ascontiguousarray(
            points["errors"], dtype=np.float32
        ),
        track_image_indexes=np.ascontiguousarray(
            tracks["image_indexes"], dtype=np.uint32
        ),
        track_feature_indexes=np.ascontiguousarray(
            tracks["feature_indexes"], dtype=np.uint32
        ),
        track_point_indexes=np.ascontiguousarray(
            tracks["point_indexes"], dtype=np.uint32
        ),
        observation_counts=observation_counts,
        measurements=measurements,
        rig_frame_data=rig_frame_data,
    )


def _merged_readings(source_reconstructions, image_names, tracks):
    """The observation readings of the merged tracks, or ``None``.

    An observation is its image and its feature, so each merged observation
    takes the row of the source observation of the same image name and feature
    index: a merge moves no keypoint and renders nothing, so the row is
    carried as the record it is. An observation no source read, or one from a
    source whose readings were taken under other options than the first
    source's that has them, is not measured. The two scores are cleared to NaN
    in every row: they were read against a source point's stored bitmap, and
    the merged reconstruction stores no bitmap of the source points (the merge
    renumbers the points and writes no patch frame). ``None`` when no source
    carries readings.
    """
    # `observation_readings` builds its dict again on every read, so read it once.
    carrying = []
    for r in source_reconstructions:
        readings = r.observation_readings
        if readings is not None:
            carrying.append((r, readings, r.track_feature_indexes))
    if not carrying:
        return None
    first = carrying[0][1]
    options = first["options"]
    keys = [k for k in first if k != "options"]

    # An observation is keyed by its image name's number in `name_ids` and
    # its feature index.
    name_ids = {}

    def image_ids(names):
        return np.array(
            [name_ids.setdefault(Path(n).as_posix(), len(name_ids)) for n in names],
            dtype=np.int64,
        )

    source_names = []
    source_features = []
    source_columns = {k: [] for k in keys}
    for recon, readings, feature_indexes in carrying:
        if readings["options"] != options:
            continue
        ids = image_ids(recon.image_names)
        source_names.append(ids[np.asarray(recon.track_image_indexes, dtype=np.int64)])
        source_features.append(np.asarray(feature_indexes, dtype=np.int64))
        for k in keys:
            source_columns[k].append(np.asarray(readings[k]))
    merged_names = image_ids(image_names)[
        np.asarray(tracks["image_indexes"], dtype=np.int64)
    ]
    merged_features = np.asarray(tracks["feature_indexes"], dtype=np.int64)
    source_names = np.concatenate(source_names)
    source_features = np.concatenate(source_features)
    stride = 1 + max(
        int(source_features.max(initial=0)), int(merged_features.max(initial=0))
    )
    # The first source observation of each key gives its row.
    source_keys, first_row = np.unique(
        source_names * stride + source_features, return_index=True
    )
    merged_keys = merged_names * stride + merged_features
    at = np.minimum(
        np.searchsorted(source_keys, merged_keys), max(len(source_keys) - 1, 0)
    )
    found = (
        source_keys[at] == merged_keys
        if len(source_keys)
        else np.zeros(len(merged_keys), dtype=bool)
    )
    rows = first_row[at[found]]

    m = len(merged_keys)
    out = {
        k: np.full((m,) + first[k].shape[1:], np.nan, dtype=first[k].dtype)
        if first[k].dtype != np.uint8
        else np.zeros((m,) + first[k].shape[1:], dtype=np.uint8)
        for k in keys
    }
    for k in keys:
        out[k][found] = np.concatenate(source_columns[k])[rows]
    out["plain_bitmap_zncc"][:] = np.nan
    out["blur_matched_bitmap_zncc"][:] = np.nan
    out["options"] = options
    return out


def _merge_rig_frame_data(images, source_reconstructions, camera_mapping):
    """Build merged rig_frame_data from merged image arrays, or None."""
    if "image_sensor_indexes" not in images:
        return None

    # Use rig/sensor definitions from the first reconstruction that has them,
    # remapping sensor_camera_indexes through the camera mapping.
    ref_rfd = None
    ref_cam_mapping = None
    for recon_idx, recon in enumerate(source_reconstructions):
        if recon.rig_frame_data is not None:
            ref_rfd = recon.rig_frame_data
            ref_cam_mapping = camera_mapping[recon_idx]
            break
    if ref_rfd is None:
        return None

    # Remap sensor_camera_indexes from the reference reconstruction's
    # camera numbering to the merged camera numbering.
    old_sensor_cam_idxs = ref_rfd["sensor_camera_indexes"]
    remapped_sensor_cam_idxs = np.array(
        [ref_cam_mapping[int(idx)] for idx in old_sensor_cam_idxs], dtype=np.uint32
    )

    return {
        "rigs_metadata": ref_rfd["rigs_metadata"],
        "sensor_camera_indexes": remapped_sensor_cam_idxs,
        "sensor_quaternions_wxyz": ref_rfd["sensor_quaternions_wxyz"],
        "sensor_translations_xyz": ref_rfd["sensor_translations_xyz"],
        "frames_metadata": {"frame_count": len(images["rig_indexes"])},
        "rig_indexes": images["rig_indexes"],
        "image_sensor_indexes": images["image_sensor_indexes"],
        "image_frame_indexes": images["image_frame_indexes"],
    }
