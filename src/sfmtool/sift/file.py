# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Helpers for `.sift` files: where an image's file lives, and arithmetic on
the affine shapes it stores. The features folder an image's file goes in is
named by `sfmtool.workspace.feature_prefix_dir`.

Reading and writing a `.sift` file is `sfmtool.fileio`'s: `SiftFile` opens
one, and `write_sift` and `SiftWriteQueue` write them.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sfmtool._sfmtool.reconstruction import SfmrReconstruction

__all__ = [
    "checked_sift_path",
    "checked_sift_path_from_recon",
    "checked_sift_paths",
    "get_sift_path_for_image",
    "get_sift_path_from_recon",
    "get_used_features_from_reconstruction",
    "sift_file_has_content",
    "compute_orientation",
    "feature_size",
    "feature_size_x",
    "feature_size_y",
]


# ---------------------------------------------------------------------------
# Affine shape / feature size utilities (previously in _sift_utils.py)
# ---------------------------------------------------------------------------


def compute_orientation(affine_shape):
    """Compute orientation angle from affine shape matrix.

    Uses the same method as COLMAP: atan2(a21, a11).

    Args:
        affine_shape: Array of shape (N, 2, 2) or (2, 2)

    Returns:
        Array of shape (N,) with orientations in radians, or a scalar.
    """
    return np.arctan2(affine_shape[..., 1, 0], affine_shape[..., 0, 0])


def feature_size_x(affine_shape):
    """Calculate x-axis feature size from affine shape matrix.

    Args:
        affine_shape: Array of shape (N, 2, 2)

    Returns:
        Array of shape (N,) with x-axis feature sizes
    """
    return np.sqrt(affine_shape[:, 0, 0] ** 2 + affine_shape[:, 1, 0] ** 2)


def feature_size_y(affine_shape):
    """Calculate y-axis feature size from affine shape matrix.

    Args:
        affine_shape: Array of shape (N, 2, 2)

    Returns:
        Array of shape (N,) with y-axis feature sizes
    """
    return np.sqrt(affine_shape[:, 0, 1] ** 2 + affine_shape[:, 1, 1] ** 2)


def feature_size(affine_shape):
    """Calculate average feature size from affine shape matrix.

    Args:
        affine_shape: Array of shape (N, 2, 2)

    Returns:
        Array of shape (N,) with average feature sizes
    """
    col0_norms = np.linalg.norm(affine_shape[:, :, 0], axis=1)
    col1_norms = np.linalg.norm(affine_shape[:, :, 1], axis=1)
    return 0.5 * (col0_norms + col1_norms)


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def get_sift_path_for_image(
    image_filename: str | Path,
    feature_tool: str | None = None,
    feature_options: dict | None = None,
    *,
    ignore_workspace: bool = False,
) -> Path:
    """Determine the .sift file path for a given image filename.

    When ``image_filename`` lies inside an SfM workspace, the
    ``feature_prefix_dir`` its config records is used directly — explicit
    ``feature_tool`` / ``feature_options`` arguments are ignored. The
    workspace's stored prefix is the source of truth and avoids re-hashing
    options that may have drifted from what was used at extraction time.

    For images outside a workspace, or when ``ignore_workspace`` is true, the
    path is recomputed from the supplied ``feature_tool`` / ``feature_options``,
    defaulting to colmap with default options. ``ignore_workspace`` is for a
    caller whose tool overrides the workspace's, as ``sfm sift --tool`` does,
    so it finds the files that extraction with the same tool wrote.
    """
    image_filename = Path(image_filename).resolve()

    from sfmtool._workspace import load_workspace_config
    from sfmtool.workspace import (
        feature_prefix_dir,
        feature_type_for_tool,
        find_workspace_for_path,
    )

    workspace_dir = (
        None if ignore_workspace else find_workspace_for_path(image_filename)
    )
    if workspace_dir is not None:
        prefix = load_workspace_config(workspace_dir)["feature_prefix_dir"]
        return image_filename.parent / prefix / (image_filename.name + ".sift")

    if feature_tool is None:
        feature_tool = "colmap"
    feature_tool = feature_tool.lower()

    if feature_options is None:
        from sfmtool.sift.extract_colmap import get_colmap_feature_options
        from sfmtool.sift.extract_opencv import get_default_opencv_feature_options
        from sfmtool.sift.extract_sfmtool import get_default_sfmtool_feature_options

        if feature_tool == "opencv":
            feature_options = get_default_opencv_feature_options()
        elif feature_tool == "sfmtool":
            feature_options = get_default_sfmtool_feature_options()
        else:
            feature_options = get_colmap_feature_options()

    feature_type = feature_type_for_tool(feature_tool, feature_options)
    prefix = feature_prefix_dir(feature_tool, feature_type, feature_options)
    return image_filename.parent / prefix / (image_filename.name + ".sift")


def get_sift_path_from_recon(
    recon: "SfmrReconstruction", image_name: str | Path
) -> Path:
    """Resolve an image's ``.sift`` path from the reconstruction's own metadata.

    The feature directory is taken from the ``feature_prefix_dir`` recorded in
    the reconstruction (the features actually used to build it), joined under the
    recon's workspace directory. Use this — rather than
    :func:`get_sift_path_for_image` — whenever the path must reflect the features
    a given reconstruction was built from, since the image's *current* on-disk
    workspace config may have drifted to a different feature set.

    ``image_name`` is the workspace-relative path as stored in
    ``recon.image_names`` (e.g. ``images/foo.jpg``).
    """
    prefix = recon.metadata()["workspace"]["contents"]["feature_prefix_dir"]
    image_rel = Path(image_name)
    return (
        Path(recon.workspace_dir) / image_rel.parent / prefix / f"{image_rel.name}.sift"
    )


def sift_file_has_content(sift_path: str | Path, content_xxh128: bytes) -> bool:
    """Whether the content hash of the ``.sift`` file is ``content_xxh128``, as
    a ``.matches`` or ``.sfmr`` file records it in ``sift_content_hashes``: the
    feature indexes of that file are rows of a ``.sift`` file only when it is."""
    from ..fileio import read_sift_metadata

    found = read_sift_metadata(str(sift_path))["content_hash"]["content_xxh128"]
    return bytes.fromhex(found) == bytes(content_xxh128)


def checked_sift_path(
    recon: "SfmrReconstruction", image_name: str, content_xxh128: bytes
) -> Path:
    """:func:`checked_sift_path_from_recon` for a caller that has read the
    image's name and its entry of ``recon.sift_content_hashes``. Both getters
    build a new list on every read, so a loop over images reads them once."""
    sift_path = get_sift_path_from_recon(recon, image_name)
    if not sift_path.exists():
        raise FileNotFoundError(
            f"SIFT file not found for {image_name}. Expected at: {sift_path}."
        )
    if not sift_file_has_content(sift_path, content_xxh128):
        raise ValueError(
            f"The .sift file {sift_path} is not the one the reconstruction was "
            "built from: its content hash is not the one the reconstruction "
            "records, so the feature indexes of its tracks do not refer to this "
            "file"
        )
    return sift_path


def checked_sift_paths(recon: "SfmrReconstruction") -> list[Path]:
    """:func:`checked_sift_path_from_recon` for every image, in image order."""
    hashes = _sift_content_hashes(recon)
    return [
        checked_sift_path(recon, name, content)
        for name, content in zip(recon.image_names, hashes)
    ]


def _sift_content_hashes(recon: "SfmrReconstruction") -> list[bytes]:
    hashes = recon.sift_content_hashes
    if hashes is None:
        raise ValueError(
            f"A reconstruction whose features are {recon.feature_source} has no "
            ".sift files"
        )
    return hashes


def checked_sift_path_from_recon(recon: "SfmrReconstruction", image_index: int) -> Path:
    """:func:`get_sift_path_from_recon` for image ``image_index`` of a
    ``sift_files`` reconstruction, checked to be the file it was built from.

    A caller that looks up features by the feature indexes of the tracks needs
    that very file: in another extraction of the photograph they are other
    features. Raises ``FileNotFoundError`` when there is no file, and
    ``ValueError`` when its content hash is not the one the reconstruction
    records, or when the reconstruction is ``embedded_patches`` and has none.
    """
    hashes = _sift_content_hashes(recon)
    return checked_sift_path(recon, recon.image_names[image_index], hashes[image_index])


# ---------------------------------------------------------------------------
# Reconstruction helpers
# ---------------------------------------------------------------------------


def get_used_features_from_reconstruction(
    recon: "SfmrReconstruction", image_path: str | Path
) -> np.ndarray:
    """Get feature indices used in a reconstruction for a specific image.

    Args:
        recon: A ``sift_files`` reconstruction
        image_path: Path to the image file, in the reconstruction's workspace

    Returns:
        Array of feature indices (0-based) used in the reconstruction.
        Empty array if the image is not in the reconstruction.

    Raises:
        ValueError: If the image is outside the reconstruction's workspace, or
            the reconstruction is ``embedded_patches``, which has no feature
            indices
    """
    from .._workspace import image_index_at_path

    if recon.track_feature_indexes is None:
        raise ValueError(
            f"A reconstruction whose features are {recon.feature_source} has no "
            "feature indices"
        )
    image_index = image_index_at_path(
        recon.image_names, recon.workspace_dir, image_path
    )
    if image_index is None:
        return np.array([], dtype=np.uint32)
    return recon.track_feature_indexes[recon.track_image_indexes == image_index]
