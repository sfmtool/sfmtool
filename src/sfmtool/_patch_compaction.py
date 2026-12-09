# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Compaction glue: assemble pre-computed patch-keypoint results into an
``embedded_patches`` reconstruction.

This is the *write* tail of the
[sift-based -> patch-based pipeline](../../specs/core/patch/sift-to-patch-reconstruction.md):
given a reconstruction, its refined :class:`PatchCloud`, and the per-point
keypoint-localization results, :func:`compact_to_embedded_patches` culls
under-supported points (and, given a validity mask, points with no valid
stored bitmap), renumbers the survivors into a dense point set, and emits a
valid ``embedded_patches`` :class:`SfmrReconstruction` (inline ``keypoints_xy``,
per-point patch frame + optional bitmaps, ``image_file_hashes``,
``feature_source = "embedded_patches"``).

:func:`image_file_hashes_from_images` / :func:`image_file_hashes_from_sift`
compute the per-image identity hashes an ``embedded_patches`` file stores in
place of the ``.sift`` link. The :mod:`sfmtool._embed_patches` orchestration and
the ``xform`` localize-keypoints op both write back through this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sfmtool._sfmtool.reconstruction import SfmrReconstruction
from sfmtool._sfmtool.patches import PatchCloud


def image_file_hashes_from_images(recon: SfmrReconstruction) -> list[bytes]:
    """The per-image ``image_file_hashes`` an ``embedded_patches`` file needs,
    computed directly from the workspace image bytes (XXH128).

    This is the image-identity hash an ``embedded_patches`` file stores in place of
    the ``.sift`` link — the same value an image's ``.sift`` records as
    ``image_file_xxh128`` (see ``specs/formats/sfmr-file-format.md``). Each entry is
    the digest's 16 bytes, most significant first, as expected by
    :meth:`SfmrReconstruction.clone_with_changes`.
    """
    from sfmtool.sift.file import xxh128_of_file

    ws = Path(recon.workspace_dir)
    return [bytes.fromhex(xxh128_of_file(ws / name)) for name in recon.image_names]


def image_file_hashes_from_sift(recon: SfmrReconstruction) -> list[bytes]:
    """The per-image ``image_file_hashes`` read from each image's ``.sift``
    ``image_file_xxh128`` metadata (hex → 16 bytes).

    This is the image-identity hash recorded when the features were extracted —
    the same value :func:`image_file_hashes_from_images` would recompute, but read
    straight from the ``.sift`` rather than re-hashing the (potentially large)
    image bytes. It matches the value ``SfmrReconstruction.to_embedded_patches``
    reads internally; :func:`embed_patches` now sources its hashes from the
    converted recon (``embedded.image_file_hashes``), so this is retained as a
    standalone helper rather than a pipeline step.

    Raises:
        FileNotFoundError: naming the image whose ``.sift`` cannot be resolved (the
            hash source the format requires for an ``embedded_patches`` file).
    """
    from sfmtool.sift.file import get_sift_path_from_recon
    from sfmtool.fileio import SiftFile

    hashes: list[bytes] = []
    for name in recon.image_names:
        sift_path = get_sift_path_from_recon(recon, name)
        try:
            meta = SiftFile(sift_path).metadata
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"no resolvable .sift for image {name!r} (needed for "
                f"image_file_hashes): {sift_path}"
            ) from e
        hashes.append(bytes.fromhex(meta["image_file_xxh128"]))
    return hashes


def reference_observations_from_images(
    recon: SfmrReconstruction, reference_images: np.ndarray
) -> np.ndarray:
    """Each point's reference observation, from the image its bitmap is the tile of.

    ``reference_images`` is ``(P,)``, one image index per point of ``recon``,
    ``-1`` where the point's bitmap names none. The result is the ``(P,)``
    int32 column ``clone_with_changes(reference_observations=...)`` takes: the
    place in the point's own track of its first observation in that image,
    ``-1`` where the point names no image or its track holds none in it.
    """
    reference_images = np.asarray(reference_images, dtype=np.int64)
    points = np.asarray(recon.track_point_indexes, dtype=np.int64)
    images = np.asarray(recon.track_image_indexes, dtype=np.int64)
    counts = np.asarray(recon.observation_counts, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    out = np.full(len(counts), -1, dtype=np.int32)
    rows = np.flatnonzero(images == reference_images[points])
    hit_points = points[rows]
    within = (rows - offsets[hit_points]).astype(np.int32)
    # `rows` is increasing, so the first index `np.unique` returns for each
    # point is its first observation in the image.
    first_points, first = np.unique(hit_points, return_index=True)
    out[first_points] = within[first]
    return out


def stored_reference_images(recon: SfmrReconstruction) -> np.ndarray:
    """The image of each point's stored reference observation.

    Returns ``(P,)`` int64, one image index per point of ``recon``, ``-1``
    where the point stores no reference observation (or ``recon`` stores none
    at all).
    """
    out = np.full(recon.point_count, -1, dtype=np.int64)
    if recon.reference_observations is None:
        return out
    stored = np.asarray(recon.reference_observations, dtype=np.int64)
    counts = np.asarray(recon.observation_counts, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    named = np.flatnonzero(stored >= 0)
    out[named] = np.asarray(recon.track_image_indexes, dtype=np.int64)[
        offsets[named] + stored[named]
    ]
    return out


def reference_images_by_point(recon: SfmrReconstruction) -> dict[int, int]:
    """``point_index -> image_index`` of each point's stored reference
    observation, for the points that store one: the ``reference_images``
    argument of ``PatchCloud.localize_keypoints`` and
    ``PatchCloud.refine_keypoints``, which align every view to that
    observation's render and leave its keypoint where it is.
    """
    images = stored_reference_images(recon)
    return {int(p): int(images[p]) for p in np.flatnonzero(images >= 0)}


def stored_keypoints_by_point(
    recon: SfmrReconstruction,
) -> dict[int, list[list[float]]]:
    """``point_index -> [[x, y], ...]``, each point's stored keypoints in the
    order of its track: the ``patch_keypoints`` of a kernel run over each
    point's track (``patch_views=None``) that starts every view where it was
    observed. Points with no observation are left out.
    """
    kxy = np.asarray(recon.keypoints_xy, dtype=np.float64).reshape(-1, 2)
    counts = np.asarray(recon.observation_counts, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return {
        int(p): kxy[offsets[p] : offsets[p + 1]].tolist()
        for p in np.flatnonzero(counts > 0)
    }


def compact_to_embedded_patches(
    recon: SfmrReconstruction,
    cloud: PatchCloud,
    localizations: list[dict[str, Any]],
    image_file_hashes: list[bytes],
    *,
    patch_bitmaps: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    min_views: int = 2,
    keep_stored_references: bool = False,
) -> SfmrReconstruction:
    """Compact per-point keypoint-localization results into an ``embedded_patches``
    reconstruction.

    Args:
        recon: The source reconstruction (provides camera poses/intrinsics, image
            names, and the per-point geometry to carry over). Its stored
            errors are not carried over: each surviving point's RMS
            reprojection error is computed again from the keypoints written.
        cloud: The refined patch cloud (its ``point_indexes`` index ``recon``'s
            points); supplies each surviving point's ``(u, v)`` frame **and** the
            finite points' stored normal, re-derived as ``normalize(u × v)`` so
            the two agree (``recon``'s own ``normals`` predate the refinement
            that rotated this cloud).
        localizations: The per-point dicts returned by
            :meth:`PatchCloud.localize_keypoints` — each ``{point_index, views,
            keypoints, ...}`` with the kept image indices and refined keypoints.
            A dict's optional ``reference_image`` names the image of the
            reference observation its views were aligned to, whose tile the
            point's bitmap is (``None``: they were aligned to nothing), and
            becomes the point's reference observation (see
            below).
        image_file_hashes: One 16-byte XXH128 per image (see
            :func:`image_file_hashes_from_images`), parallel to ``recon.image_names``.
        patch_bitmaps: Optional ``(point_count, R, R, 4)`` uint8 stored bitmaps
            scattered per source point (the pipeline sources these from
            ``refine_keypoints(render_bitmaps=True)``, each the reference view's
            tile at the final keypoints; ``PatchCloud.render_bitmaps``'
            bitmaps fit too); culled to the survivors and stored as the patch
            bitmaps.
        valid: Optional bool mask per source point (parallel to ``recon``'s
            points): ``True`` where the keypoint refiner produced a valid
            stored bitmap for the point. When given, a ``False``
            point is **dropped** — uniformly for finite and infinity points (a
            culled point would otherwise be kept with an all-black bitmap).
            ``None`` skips the validity cull (``min_views`` still applies).
        min_views: Drop a point whose kept-view count is below this.
        keep_stored_references: For a writer that writes no bitmap
            (``xform --localize-keypoints``): each point keeps the reference
            observation ``recon`` stores for it wherever the new track still
            holds that image, whatever its views were aligned to, and takes
            the image its localization names only where it stores none or
            the stored image left its track.

    Each surviving point's reference observation is the observation, in its
    new track, of the image its views were aligned to, so that the keypoints,
    the bitmap and the reference agree (unless ``keep_stored_references``,
    above). Where the localization carries
    ``reference_image``, that is the image; ``None`` gives ``-1`` (the views
    were aligned to nothing, and there is no bitmap).
    The kernels align to a point's stored reference whenever it is in the
    patch views and renders, so a stored reference survives a refinement that
    moves keypoints or the frame, and is replaced only where it could not be
    used. Where the localization carries no ``reference_image``, the point
    keeps the reference observation ``recon`` stores for it if the new track
    still holds that image, and ``-1`` otherwise. A kept reference's bitmap is
    not necessarily that observation's render at the stored ``f32`` values,
    so a caller passing ``patch_bitmaps`` renders those points again
    (:func:`render_from_references`).

    Returns:
        A new ``embedded_patches`` :class:`SfmrReconstruction`, ready to ``save()``.

    Raises:
        ValueError: if ``image_file_hashes`` is not parallel to the images, or no
            point survives the ``min_views`` / validity cull.
    """
    n_images = recon.image_count
    if len(image_file_hashes) != n_images:
        raise ValueError(
            f"image_file_hashes has {len(image_file_hashes)} entries, "
            f"expected one per image ({n_images})"
        )
    if min_views < 1:
        # Every kept point needs at least one observation (the format requires
        # observation_counts >= 1); a track of 1 is already degenerate, so the
        # meaningful floor is >= 1 here and the pipeline default is 2.
        raise ValueError(f"min_views must be >= 1, got {min_views}")

    cloud_pids = np.asarray(cloud.point_indexes)
    pid_to_cloud = {int(p): i for i, p in enumerate(cloud_pids)}
    loc_by_pid = {int(loc["point_index"]): loc for loc in localizations}
    valid_arr = None if valid is None else np.asarray(valid, dtype=bool)

    # Survivors: points with a patch, at least `min_views` kept observations, and
    # (when a validity mask is given) a valid stored bitmap — the same rule for
    # finite and infinity points — in ascending source-point order (so the
    # renumbering is deterministic).
    survivors = sorted(
        pid
        for pid, loc in loc_by_pid.items()
        if pid in pid_to_cloud
        and len(np.asarray(loc["views"])) >= min_views
        and (valid_arr is None or bool(valid_arr[pid]))
    )
    if not survivors:
        raise ValueError(
            f"no point survived the min_views={min_views} / validity cull "
            f"({len(loc_by_pid)} points localized)"
        )

    # Per-point arrays, sliced to survivors in the new dense order. `positions_xyzw`
    # (homogeneous) carries each point's `w`, so a point at infinity (`w == 0`)
    # stays at infinity through the rebuild, both as a point and as the centre
    # of its patch in `from_halfvec_arrays`.
    positions_xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64)[survivors]
    colors = np.asarray(recon.colors, dtype=np.uint8)[survivors]
    normals = (
        np.asarray(recon.normals, dtype=np.float32)[survivors]
        if recon.has_normals
        else None
    )

    # Surviving patch frame as half-extent vectors, then a renumbered cloud whose
    # point_indexes are the new dense indices (0..len(survivors)-1).
    p_new = len(survivors)
    u_xyz = np.zeros((p_new, 3), dtype=np.float32)
    v_xyz = np.zeros((p_new, 3), dtype=np.float32)
    for new_id, old_id in enumerate(survivors):
        patch = cloud[pid_to_cloud[old_id]]
        he = patch.half_extent
        u_xyz[new_id] = np.asarray(patch.u_axis, dtype=np.float64) * he[0]
        v_xyz[new_id] = np.asarray(patch.v_axis, dtype=np.float64) * he[1]
    culled_cloud = PatchCloud.from_halfvec_arrays(u_xyz, v_xyz, positions_xyzw)
    # from_halfvec_arrays drops zero-`u` rows; every survivor must keep a frame, or
    # the cloud's point_indexes would no longer be the dense 0..P_new-1 the scatter
    # below relies on (and the survivor would be left frameless).
    if len(culled_cloud) != p_new:
        raise ValueError(
            "a surviving point has a degenerate (zero-length) patch u-axis; "
            "cannot build its embedded_patches frame"
        )

    # The stored normal must describe the frame that is actually written. `cloud`
    # arrives carrying the refined frames (embed-patches takes them from the
    # grown-plane normal step's output), while `recon.normals` is the
    # pre-refinement array — carrying it through
    # verbatim would store a plane the refinement has moved away from. Re-derive
    # each finite survivor's normal from its own surviving half-vectors:
    # `normalize(u × v)` is the patch frame's outward normal by definition (see
    # `specs/formats/sfmr-file-format.md`, "Per-point patch frame"). A point at
    # infinity keeps its stored row — the format leaves its `normals_xyz` at
    # `(0, 0, 0)` because the normal is implied by the direction, and the refiner
    # never moves its fixed tangent-sphere frame.
    if normals is not None:
        finite = ~np.asarray(recon.point_is_at_infinity)[survivors]
        cross = np.cross(
            u_xyz[finite].astype(np.float64), v_xyz[finite].astype(np.float64)
        )
        lengths = np.linalg.norm(cross, axis=1)
        # A collinear u/v spans no plane (from_halfvec_arrays only rejects a zero
        # `u`); such a row keeps its stored normal rather than dividing by zero.
        ok = lengths > 0.0
        rows = np.flatnonzero(finite)[ok]
        normals[rows] = (cross[ok] / lengths[ok, None]).astype(np.float32)

    new_bitmaps = None
    if patch_bitmaps is not None:
        new_bitmaps = np.ascontiguousarray(
            np.asarray(patch_bitmaps, dtype=np.uint8)[survivors]
        )

    # The image of each source point's stored reference observation, -1 where
    # it stores none.
    stored_references = stored_reference_images(recon)

    # Flat, point-then-image-sorted observations and parallel keypoints. Each
    # point's reference observation is the place in its sorted track of the
    # image of the reference its views were aligned to (``reference_image`` on
    # its localization), or, where the localization does not say, of the image
    # its stored reference observation was in; -1 where there is none.
    track_image_indexes: list[int] = []
    track_point_indexes: list[int] = []
    keypoints: list[np.ndarray] = []
    reference_observations = np.full(p_new, -1, dtype=np.int32)
    for new_id, old_id in enumerate(survivors):
        loc = loc_by_pid[old_id]
        views = np.asarray(loc["views"], dtype=np.uint32)
        kpts = np.asarray(loc["keypoints"], dtype=np.float32).reshape(-1, 2)
        # The reference the views were aligned to, where the localization
        # says, else the stored one; with `keep_stored_references`, the
        # stored one first. Recorded only where its image is in the track.
        stored_image = int(stored_references[old_id])
        if "reference_image" in loc:
            aligned = loc["reference_image"]
            candidates = [-1 if aligned is None else int(aligned)]
            if keep_stored_references:
                candidates.insert(0, stored_image)
        else:
            candidates = [stored_image]
        reference_image = next(
            (c for c in candidates if c >= 0 and bool(np.any(views == c))), None
        )
        for k, j in enumerate(np.argsort(views, kind="stable")):
            if reference_image is not None and int(views[j]) == int(reference_image):
                if reference_observations[new_id] < 0:
                    reference_observations[new_id] = k
            track_image_indexes.append(int(views[j]))
            track_point_indexes.append(new_id)
            keypoints.append(kpts[j])

    keypoints_xy = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
    track_image_indexes_arr = np.asarray(track_image_indexes, dtype=np.uint32)
    track_point_indexes_arr = np.asarray(track_point_indexes, dtype=np.uint32)

    # The localizer keeps keypoints strictly in-frame in f64, but the f32 the format
    # stores can round a near-edge value up to exactly the width/height, which the
    # writer's `< width` (f32) check then rejects — failing the whole save. Clamp
    # each stored keypoint to the largest in-frame f32 for its image's camera.
    # The shared camera's size is the image's: an adjustment does not change it.
    cam_idx = np.asarray(recon.camera_indexes)
    cams = recon.cameras
    img_w = np.array([cams[int(c)].width for c in cam_idx], dtype=np.float32)
    img_h = np.array([cams[int(c)].height for c in cam_idx], dtype=np.float32)
    zero = np.float32(0.0)
    u_max = np.nextafter(img_w[track_image_indexes_arr], zero)
    v_max = np.nextafter(img_h[track_image_indexes_arr], zero)
    keypoints_xy[:, 0] = np.clip(keypoints_xy[:, 0], zero, u_max)
    keypoints_xy[:, 1] = np.clip(keypoints_xy[:, 1], zero, v_max)
    # feature_indexes are ignored for embedded_patches but must accompany the other
    # two track arrays in clone_with_changes.
    track_feature_indexes = np.zeros(len(track_image_indexes), dtype=np.uint32)

    # `positions` first so the point set is resized before the per-point arrays and
    # the patch frame are applied (clone_with_changes processes kwargs in order).
    kwargs: dict[str, Any] = {
        "positions": positions_xyzw,
        "colors": colors,
    }
    if normals is not None:
        kwargs["normals"] = normals
    kwargs["patches"] = culled_cloud
    kwargs["feature_source"] = "embedded_patches"
    kwargs["image_file_hashes"] = list(image_file_hashes)
    kwargs["keypoints_xy"] = keypoints_xy
    kwargs["track_image_indexes"] = track_image_indexes_arr
    kwargs["track_feature_indexes"] = track_feature_indexes
    kwargs["track_point_indexes"] = track_point_indexes_arr
    if new_bitmaps is not None:
        kwargs["patch_bitmaps"] = new_bitmaps
    kwargs["reference_observations"] = reference_observations
    # Each survivor is the source point it was culled from, so a held patch
    # surface keeps the rows of every survivor whose patch frame is unchanged.
    kwargs["source_point_indexes"] = np.asarray(survivors, dtype=np.int64)

    out = recon.clone_with_changes(**kwargs)
    # The tracks and keypoints are new, so the input's stored errors describe
    # other observations. Score every point again on the keypoints written.
    out.recompute_point_errors()
    return out


def render_from_references(
    recon: SfmrReconstruction,
    images,
    bitmaps: np.ndarray,
    references: np.ndarray,
    *,
    resolution: int,
    sampler: str = "per_view",
) -> tuple[np.ndarray, np.ndarray]:
    """Render each point's bitmap from its reference, as ``recon`` stores it.

    ``recon`` carries the final patch frames and keypoints, and the reference
    observation each point is to be rendered from (``-1`` where none has been
    chosen). ``bitmaps`` and ``references`` are a render of every point by the
    reference-view rule, such as a refinement's. Each point ``recon`` stores a
    reference for keeps it, and a point at ``-1`` takes the one in
    ``references``. Every point with a reference then gets that observation's
    tile rendered from ``recon`` itself
    (``PatchCloud.render_bitmaps(referenced_only=True)``), and a point left at
    ``-1`` keeps its row from ``bitmaps``, which a refinement leaves zero. So a refinement
    that moves keypoints or the frame keeps each point's reference, and each
    referenced bitmap is rendered from the ``f32`` keypoints and frame the
    file stores rather than the refiner's ``f64`` ones, which makes it
    byte-identical to what ``--drop-patch-bitmaps`` then
    ``--add-patch-bitmaps`` renders for the point.

    Returns:
        ``(bitmaps, references)``, as
        ``clone_with_changes(patch_bitmaps=..., reference_observations=...)``
        takes them.
    """
    references = np.asarray(references, dtype=np.int32)
    stored = recon.reference_observations
    if stored is not None:
        stored = np.asarray(stored, dtype=np.int32)
        references = np.where(stored >= 0, stored, references).astype(np.int32)
    named = references >= 0
    bitmaps = np.array(bitmaps, dtype=np.uint8, copy=True)
    if not named.any():
        return bitmaps, references
    picked = recon.clone_with_changes(reference_observations=references)
    own, _ = picked.patches.render_bitmaps(
        picked, images, resolution=resolution, sampler=sampler, referenced_only=True
    )
    bitmaps[named] = np.asarray(own)[named]
    return bitmaps, references


def with_observation_readings(
    recon: SfmrReconstruction,
    images: Any,
    *,
    resolution: int,
    sampler: str = "per_view",
) -> SfmrReconstruction:
    """``recon`` with every observation read again on its own render.

    Each observation's tile is rendered at its stored keypoint through its
    point's patch, as the stored bitmap is, and read for its self-similarity
    ellipse, viewing angle, tilt and zoom, and its plain and blur-matched
    scores against the point's stored bitmap
    (``PatchCloud.read_observations``). Call it once the bitmaps and the
    references are final, so the scores read the bitmaps the file stores. A
    writer that renders the observations' tiles writes these rows; a value
    without patch frames is returned unchanged.
    """
    cloud = recon.patches
    if cloud is None or recon.keypoints_xy is None:
        return recon
    readings = cloud.read_observations(
        recon, images, resolution=resolution, sampler=sampler
    )
    return recon.clone_with_changes(observation_readings=readings)
