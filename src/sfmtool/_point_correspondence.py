# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities for finding corresponding 3D points between SfM reconstructions.

See ``specs/core/reconstruction/point-correspondence.md``.
"""

import numpy as np

from ._sfmtool.reconstruction import SfmrReconstruction
from ._sfmtool.analysis import (
    find_point_correspondences as _rust_find_point_correspondences,
    find_point_correspondences_by_coordinate as _rust_find_point_correspondences_by_coordinate,
)
from ._sfmtool.fileio import read_sift_partial
from .sift.file import checked_sift_path


class NoPointCorrespondencesError(ValueError):
    """The point finders found no finite point correspondence.

    Raised only for that outcome, so a caller can tell it from a failure to
    read the reconstructions' keypoints, such as a ``.sift`` file that no
    longer matches its reconstruction.
    """


def _finite_pair_mask(
    source_recon: SfmrReconstruction,
    source_ids: np.ndarray,
    target_recon: SfmrReconstruction,
    target_ids: np.ndarray,
) -> np.ndarray:
    """Boolean mask of correspondence pairs whose source AND target are finite.

    A point at infinity (``w = 0``) stores a unit bearing direction in
    ``positions``, not a metric location, so it cannot anchor a positional
    comparison or a merge. Such pairs are dropped before positions are read.
    """
    src_inf = np.asarray(source_recon.point_is_at_infinity, dtype=bool)
    tgt_inf = np.asarray(target_recon.point_is_at_infinity, dtype=bool)
    return ~(src_inf[source_ids] | tgt_inf[target_ids])


def _finite_point_pairs(
    source_recon: SfmrReconstruction,
    target_recon: SfmrReconstruction,
    shared_images: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pair the two reconstructions' 3D points that share a feature observation.

    Calls the Rust feature-index finder on the shared image pairs, then drops
    every pair whose source or target point is at infinity (see
    :func:`_finite_pair_mask`).

    Returns:
        Tuple of the parallel ``source_ids`` and ``target_ids`` arrays of the
        finite pairs, and the number of pairs found before the infinity filter.
    """
    shared_src = np.array([s for s, _ in shared_images], dtype=np.uint32)
    shared_tgt = np.array([t for _, t in shared_images], dtype=np.uint32)

    source_ids, target_ids = _rust_find_point_correspondences(
        source_recon.track_image_indexes.astype(np.uint32),
        source_recon.track_feature_indexes.astype(np.uint32),
        source_recon.track_point_indexes.astype(np.uint32),
        target_recon.track_image_indexes.astype(np.uint32),
        target_recon.track_feature_indexes.astype(np.uint32),
        target_recon.track_point_indexes.astype(np.uint32),
        shared_src,
        shared_tgt,
    )
    found_count = len(source_ids)
    if found_count == 0:
        return source_ids, target_ids, 0

    finite = _finite_pair_mask(source_recon, source_ids, target_recon, target_ids)
    return source_ids[finite], target_ids[finite], found_count


def find_point_correspondences(
    source_recon: SfmrReconstruction,
    target_recon: SfmrReconstruction,
    shared_images: list[tuple[int, int]],
) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    """Find corresponding 3D points between two reconstructions.

    Uses shared images to find features that appear in both reconstructions
    (at the same feature index), then maps those features to their respective
    3D points to establish point-to-point correspondences.

    Args:
        source_recon: Source SfmrReconstruction object
        target_recon: Target SfmrReconstruction object
        shared_images: List of (source_img_idx, target_img_idx) pairs

    Returns:
        Tuple of:
        - correspondences: Dict mapping source_point_id -> target_point_id
        - source_positions: (N, 3) array of source point positions
        - target_positions: (N, 3) array of target point positions

    Raises:
        NoPointCorrespondencesError: If no point correspondences are found
    """
    # Pairs involving a point at infinity are dropped: its position is a
    # direction, not a metric location, and would corrupt any positional or
    # similarity use.
    source_ids, target_ids, found_count = _finite_point_pairs(
        source_recon, target_recon, shared_images
    )

    if found_count == 0:
        raise NoPointCorrespondencesError(
            "No point correspondences found. "
            "This may indicate no shared features or incompatible reconstructions."
        )
    if len(source_ids) == 0:
        raise NoPointCorrespondencesError(
            "No finite point correspondences found "
            "(every shared 3D point is at infinity)."
        )

    correspondences = dict(zip(source_ids.tolist(), target_ids.tolist()))
    source_positions = source_recon.positions[source_ids]
    target_positions = target_recon.positions[target_ids]
    return correspondences, source_positions, target_positions


def observation_xy_by_image(
    recon: SfmrReconstruction,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Group a reconstruction's observations by image, with their 2D keypoint
    coordinates.

    Returns a mapping ``image_index -> (xy, point_ids)`` where ``xy`` is an
    ``(K, 2)`` float64 array of pixel positions and ``point_ids`` is the parallel
    ``(K,)`` array of 3D point ids. The keys are the images with at least one
    observation, in ascending order, and each image's observations keep their
    order in the tracks.

    The positions are the reconstruction's inline ``keypoints_xy``. Only a
    ``sift_files`` reconstruction without that column, one loaded from an older
    file whose ``.sift`` files could not supply it, has them read from the
    ``.sift`` files: a missing one raises ``FileNotFoundError``, and one that is
    not the file the reconstruction was built from ``ValueError``.
    """
    track_image_indexes = np.asarray(recon.track_image_indexes)
    track_point_indexes = np.asarray(recon.track_point_indexes)
    order = np.argsort(track_image_indexes, kind="stable")
    images, starts = np.unique(track_image_indexes[order], return_index=True)
    rows_by_image = dict(zip(images.tolist(), np.split(order, starts[1:])))

    inline_xy = recon.keypoints_xy
    if inline_xy is not None:
        xy = np.asarray(inline_xy, dtype=np.float64)
        return {
            image: (xy[rows], track_point_indexes[rows])
            for image, rows in rows_by_image.items()
        }

    track_feature_indexes = np.asarray(recon.track_feature_indexes)
    image_names = recon.image_names
    content_hashes = recon.sift_content_hashes
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for img_idx, rows in rows_by_image.items():
        feat_idxs = track_feature_indexes[rows]
        image_rel = image_names[img_idx]
        try:
            sift_path = checked_sift_path(recon, image_rel, content_hashes[img_idx])
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"{e} The reconstruction holds no keypoint positions of its own, "
                "so they are read from its workspace .sift files; run feature "
                "extraction in that workspace."
            ) from e

        sift_data = read_sift_partial(str(sift_path), int(feat_idxs.max()) + 1)
        positions = np.asarray(sift_data["positions_xy"], dtype=np.float64)
        if int(feat_idxs.max()) >= len(positions):
            raise ValueError(
                f"Reconstruction references feature index {int(feat_idxs.max())} "
                f"for '{image_rel}' but its .sift file at {sift_path} has only "
                f"{len(positions)} feature(s)."
            )
        out[img_idx] = (positions[feat_idxs], track_point_indexes[rows])
    return out


def _vote_point_correspondences(
    source_by_image: dict[int, tuple[np.ndarray, np.ndarray]],
    target_by_image: dict[int, tuple[np.ndarray, np.ndarray]],
    shared_images: list[tuple[int, int]],
    pixel_threshold: float,
    min_votes: int,
) -> dict[int, int]:
    """Vote source->target 3D point correspondences from per-image observations.

    For each shared image, observations are matched by *mutual* nearest 2D
    keypoint within ``pixel_threshold`` pixels. Each such match casts one vote
    for the ``(source_point, target_point)`` pair. The votes are then resolved
    greedily into a one-to-one mapping (strongest-supported pairs first), keeping
    only pairs with at least ``min_votes`` supporting images.

    Equally near keypoints resolve to the one listed first for that image, and
    pairs with equal votes are taken in the order their first vote was cast.

    This is the pure, sift-free core of
    :func:`find_point_correspondences_by_coordinate` and is unit-testable with
    synthetic observation dicts. The matching itself is the Rust
    ``find_point_correspondences_by_coordinate`` binding; this flattens the
    dicts into the track-column layout it takes.
    """

    def flatten(by_image):
        images, xy, pids = [], [], []
        for img_idx, (img_xy, img_pids) in by_image.items():
            n = len(img_pids)
            images.append(np.full(n, img_idx, dtype=np.uint32))
            xy.append(np.asarray(img_xy, dtype=np.float64).reshape(n, 2))
            pids.append(np.asarray(img_pids).astype(np.uint32))
        if not images:
            return (
                np.zeros(0, dtype=np.uint32),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.uint32),
            )
        return np.concatenate(images), np.concatenate(xy), np.concatenate(pids)

    src_images, src_xy, src_pids = flatten(source_by_image)
    tgt_images, tgt_xy, tgt_pids = flatten(target_by_image)
    source_ids, target_ids = _rust_find_point_correspondences_by_coordinate(
        src_images,
        src_xy,
        src_pids,
        tgt_images,
        tgt_xy,
        tgt_pids,
        np.array([s for s, _ in shared_images], dtype=np.uint32),
        np.array([t for _, t in shared_images], dtype=np.uint32),
        pixel_threshold=float(pixel_threshold),
        min_votes=max(int(min_votes), 0),
    )
    return dict(zip(source_ids.tolist(), target_ids.tolist()))


def find_point_correspondences_by_coordinate(
    source_recon: SfmrReconstruction,
    target_recon: SfmrReconstruction,
    shared_images: list[tuple[int, int]],
    pixel_threshold: float = 2.0,
    min_votes: int = 2,
) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    """Find corresponding 3D points by matching observation keypoint coordinates.

    Unlike :func:`find_point_correspondences`, which keys observations on their
    feature *index* and therefore requires both reconstructions to reference the
    same ``.sift`` files, this matches observations in shared images by 2D pixel
    proximity. That makes it robust to different feature backends (e.g. COLMAP
    SIFT vs the sfmtool extractor), where the same scene keypoint lands at the
    same pixel but under a different feature index.

    For each shared image the two reconstructions' observations are matched by
    mutual nearest 2D keypoint within ``pixel_threshold`` pixels; each match
    votes for the ``(source_point, target_point)`` pair it links, and the votes
    are resolved into a one-to-one point mapping requiring at least ``min_votes``
    supporting images.

    The keypoints are those the reconstructions hold inline, so the ``.sift``
    files are not read, except for a reconstruction without that column
    (:func:`observation_xy_by_image`).

    Args:
        source_recon: Source SfmrReconstruction object
        target_recon: Target SfmrReconstruction object
        shared_images: List of (source_img_idx, target_img_idx) pairs
        pixel_threshold: Max 2D keypoint distance (pixels) to call a match
        min_votes: Minimum number of shared images supporting a point pair

    Returns:
        Tuple of:
        - correspondences: Dict mapping source_point_id -> target_point_id
        - source_positions: (N, 3) array of source point positions
        - target_positions: (N, 3) array of target point positions

    Raises:
        NoPointCorrespondencesError: If no point correspondences are found
    """
    source_by_image = observation_xy_by_image(source_recon)
    target_by_image = observation_xy_by_image(target_recon)

    correspondences = _vote_point_correspondences(
        source_by_image,
        target_by_image,
        shared_images,
        pixel_threshold=pixel_threshold,
        min_votes=min_votes,
    )

    if not correspondences:
        raise NoPointCorrespondencesError(
            "No point correspondences found by coordinate matching. "
            "Try a larger pixel_threshold or check that the reconstructions "
            "cover the same images."
        )

    source_ids = np.array(list(correspondences.keys()), dtype=np.int64)
    target_ids = np.array(list(correspondences.values()), dtype=np.int64)

    # Drop pairs involving a point at infinity (a direction, not a location).
    finite = _finite_pair_mask(source_recon, source_ids, target_recon, target_ids)
    source_ids = source_ids[finite]
    target_ids = target_ids[finite]
    if len(source_ids) == 0:
        raise NoPointCorrespondencesError(
            "No finite point correspondences found by coordinate matching "
            "(every matched 3D point is at infinity)."
        )
    correspondences = dict(zip(source_ids.tolist(), target_ids.tolist()))

    source_positions = source_recon.positions[source_ids]
    target_positions = target_recon.positions[target_ids]
    return correspondences, source_positions, target_positions
