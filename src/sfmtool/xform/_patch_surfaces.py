# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``sfm xform`` steps that put a reconstruction into patch surfaces and
take it out again.

Holding patch surfaces is a mode a reconstruction is converted into, as it is
converted into embedded patches. ``--to-patch-surfaces`` gives every point an
unmeasured patch surface, so a later ``--refine-normals method=masked_plane``
stores each surface it measures; ``--drop-patch-surfaces`` discards them,
measured surfaces included, and renders and reads the measured points again on
their flat squares from the workspace's photographs. Both are
``SfmrReconstruction`` bindings, with the rules in
``specs/core/reconstruction/patch-surface.md``.

See ``specs/cli/reconstruction/xform/xform-command.md``.
"""

from .._progress import _poll_progress
from .._sfmtool.reconstruction import SfmrReconstruction


class ToPatchSurfacesTransform:
    """Give every point an unmeasured patch surface
    (``SfmrReconstruction.to_patch_surfaces``).

    Refused, with the binding's ``ValueError``, on a reconstruction with no
    patch frames and on one that already holds patch surfaces.
    """

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        with _poll_progress(print, recon.point_count) as counter:
            out = recon.to_patch_surfaces(progress=counter)
        print(
            f"  Converted to patch surfaces: {out.point_count} points unmeasured, "
            f"{out.patch_surface_resolution}x{out.patch_surface_resolution} texels"
        )
        return out

    def description(self) -> str:
        return "To patch surfaces (every point unmeasured)"


class DropPatchSurfacesTransform:
    """Discard the patch surfaces, measured ones included
    (``SfmrReconstruction.drop_patch_surfaces``), rendering and reading each
    measured point's bitmap and readings again on its flat square from the
    workspace's photographs.

    The photographs are read only where some point is measured and the
    reconstruction stores bitmaps or readings to make again; a missing one is
    a ``FileNotFoundError``, as for every step that reads photographs.
    """

    # `apply_transforms` passes this step the run's photograph cache.
    reads_photographs = True

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        status = recon.patch_surface_status
        if status is None:
            print("  No patch surfaces to drop")
            return recon
        measured = int((status == 1).sum())
        images = None
        if measured and (
            recon.patch_bitmap_resolution is not None
            or recon.observation_readings is not None
        ):
            from ..patches import ImagePyramidSet

            images = ImagePyramidSet.read(recon, cache=cache)
        with _poll_progress(print, measured) as counter:
            out, how = recon.drop_patch_surfaces(images, progress=counter)
        line = (
            f"  Dropped the patch surfaces of {recon.point_count} points, "
            f"discarding {measured} measured surfaces"
        )
        if how == "rendered_again":
            line += (
                "; those points' bitmaps and readings were rendered again on the "
                "flat square"
            )
        elif how == "cleared":
            line += (
                "; the patch bitmaps were dropped and those points' readings cleared"
            )
        print(line)
        return out

    def description(self) -> str:
        return "Drop patch surfaces (measured surfaces discarded)"
