# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared point-based alignment for the `align-to` family of transforms.

Aligning a reconstruction to another one by 3D point correspondences is the
same computation whatever supplies the target: what differs is only where the
target reconstruction comes from. This module holds that computation once;
subclasses supply the target and the name to announce it under.
"""

from ..align.by_points import estimate_alignment_from_points
from .._sfmtool.analysis import pair_images
from .._sfmtool.reconstruction import SfmrReconstruction


class AlignToPointsTransform:
    """Align a reconstruction to a target one using 3D point correspondences.

    Subclasses implement `_target_recon` (the reconstruction to align onto)
    and `_target_label` (how that target is named in the progress line).
    """

    def _target_recon(self) -> SfmrReconstruction:
        """Return the reconstruction to align onto."""
        raise NotImplementedError

    def _target_label(self) -> str:
        """Return a human-readable name for the target, for the progress line."""
        raise NotImplementedError

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        target_recon = self._target_recon()

        print(f"  Aligning to {self._target_label()} using 3D points...")

        # Images are paired by file hash, then by name.
        pairing = pair_images(
            recon.image_names,
            recon.find_image_file_hashes(),
            target_recon.image_names,
            target_recon.find_image_file_hashes(),
        )
        shared_images = [(int(s), int(t)) for s, t in pairing["pairs"]]

        if not shared_images:
            raise ValueError(
                "Insufficient overlap: the two reconstructions share no images "
                f"({pairing['summary']})"
            )

        print(f"    Found {len(shared_images)} common images ({pairing['summary']})")

        alignment = estimate_alignment_from_points(
            source_recon=recon,
            targets=[(target_recon, shared_images)],
        )

        print(
            f"    Found {alignment.n_point_correspondences} point correspondences, "
            f"{alignment.n_inliers} inliers"
        )
        print(
            f"    Weighted RMS: {alignment.point_rms_error:.6f}, "
            f"normalised RMS: {alignment.normalised_rms:.2f}"
        )
        for warning in alignment.warnings:
            print(f"    WARNING: {warning}")
        print(f"    Transform scale: {alignment.transform.scale:.6f}")
        print(f"    Transform translation: {alignment.transform.translation}")

        return alignment.transform @ recon
