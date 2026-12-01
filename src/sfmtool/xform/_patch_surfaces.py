# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``sfm xform`` steps that put a reconstruction into patch surfaces and
take it out again.

Holding patch surfaces is a mode a reconstruction is converted into, as it is
converted into embedded patches. ``--to-patch-surfaces`` gives every point an
unmeasured patch surface, so a later ``--refine-normals method=masked_plane``
stores each surface it measures; ``--drop-patch-surfaces`` discards them,
measured surfaces included. Both are ``SfmrReconstruction`` bindings, with the
rules in ``specs/core/reconstruction/patch-surface.md``.

See ``specs/cli/reconstruction/xform/xform-command.md``.
"""

from .._sfmtool.reconstruction import SfmrReconstruction


class ToPatchSurfacesTransform:
    """Give every point an unmeasured patch surface
    (``SfmrReconstruction.to_patch_surfaces``).

    Refused, with the binding's ``ValueError``, on a reconstruction with no
    patch frames and on one that already holds patch surfaces.
    """

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        out = recon.to_patch_surfaces()
        print(
            f"  Converted to patch surfaces: {out.point_count} points unmeasured, "
            f"{out.patch_surface_resolution}x{out.patch_surface_resolution} texels"
        )
        return out

    def description(self) -> str:
        return "To patch surfaces (every point unmeasured)"


class DropPatchSurfacesTransform:
    """Discard the patch surfaces, measured ones included
    (``SfmrReconstruction.drop_patch_surfaces``), keeping every row of
    everything else."""

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        status = recon.patch_surface_status
        if status is None:
            print("  No patch surfaces to drop")
            return recon
        measured = int((status == 1).sum())
        print(
            f"  Dropping the patch surfaces of {recon.point_count} points, "
            f"discarding {measured} measured surfaces"
        )
        return recon.drop_patch_surfaces()

    def description(self) -> str:
        return "Drop patch surfaces (measured surfaces discarded)"
