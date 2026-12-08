# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Normal refinement as an ``sfm xform`` operation.

``RefineNormalsTransform`` turns each finite point's patch to its masked-plane
normal, or to its grown-plane or pairwise-flow normal, through
``sfmtool.bench.refine_normals``, reading the workspace's source images. It
removes no point and moves no centre and no keypoint. See
``specs/cli/reconstruction/xform/refine-normals-command.md`` and
``specs/core/bench/refine-normals.md``.
"""

import math

from .._progress import _poll_count
from .._sfmtool.bench import REFINE_NORMALS_METHODS
from .._sfmtool.reconstruction import SfmrReconstruction


class RefineNormalsTransform:
    """Turn every finite point's patch to its masked-plane normal, or another step's.

    Each point is put through the bench's *Masked Plane Normal* (or, with
    ``method="grown_plane"``, the grown-plane normal, and with
    ``method="pairwise_flow"``, the pairwise-flow normal) and *Commit* with
    every observation kept (``sfmtool.bench.refine_normals`` with that
    ``method`` and the step's default settings), so a turned point gets a new
    normal, patch frame, colour and readings, and a new bitmap where the
    reconstruction stores bitmaps; in a reconstruction that holds patch
    surfaces, the masked-plane normal also gives it the patch surface it
    measured. Requires an ``embedded_patches``
    reconstruction (enforced by ``apply_transforms``).
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(self, method: str = "masked_plane"):
        if method not in REFINE_NORMALS_METHODS:
            raise ValueError(
                f"method must be one of {REFINE_NORMALS_METHODS}, got {method!r}"
            )
        self.method = method

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        from .._sfmtool.bench import refine_normals
        from ..patches import ImagePyramidSet

        # Refuse a value with no patch frames before the photographs are
        # decoded, naming the step that builds them.
        if recon.patches is None:
            raise ValueError(
                "reconstruction has no patch frames to refine; expected "
                "embedded_patches (run `sfm xform --to-embedded-patches` first)"
            )
        images = ImagePyramidSet.read(recon, cache=cache)
        print(
            f"  Refining the normals of {recon.point_count} points "
            f"across {recon.image_count} images..."
        )
        # The run echoes its count of points every few seconds, and Ctrl-C
        # stops it: the binding runs Python's signal handlers while it waits,
        # and raises their KeyboardInterrupt.
        try:
            with _poll_count(print, recon.point_count, unit="points") as progress:
                out, report = refine_normals(
                    recon, images, method=self.method, progress=progress
                )
        except ValueError as e:
            raise ValueError(f"--refine-normals: {e}") from e
        print(_summary(report, self.method))
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        return f"Refine normals ({self.method.replace('_', ' ')})"


def _summary(report: dict, method: str) -> str:
    """The one-line ``xform`` summary of a refinement's report.

    The figures after the turned count and the reasons a normal was left
    unchanged are those of ``method``'s step. The measured patch surfaces the
    step discarded are counted where there are any.
    """
    line = f"  Turned {report['turned']} of {report['read']} normals"
    if method == "masked_plane":
        if report["turned"]:
            # A point reports its surface only where the reconstruction
            # holds patch surfaces.
            measured = (
                f"; {report['measured_surfaces']} with a measured patch surface"
                if any("surface" in p for p in report["points"])
                else ""
            )
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°; "
                f"{report['grown_plane_only']} with no masked fit{measured})"
            )
        line += f"; left unchanged: {report['no_masked_fit']} with no plane found"
    elif method == "pairwise_flow":
        if report["turned"]:
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°; "
                f"{report['single_pair']} from a single pair)"
            )
        line += (
            f"; left unchanged: {report['undetermined']} undetermined, "
            f"{report['unstable']} unstable"
        )
    else:
        if report["turned"]:
            agreement = report["mean_agreement"]
            agreement_text = "n/a" if math.isnan(agreement) else f"{agreement:.2f}"
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°, "
                f"mean agreement {agreement_text}; "
                f"{report['low_confidence']} low-confidence)"
            )
        line += (
            f"; left unchanged: {report['none_joined']} no view joined, "
            f"{report['weak_turn']} large turn on weak evidence"
        )
    line += f", {report['kept']} refused or with no bitmap"
    discarded = report["discarded_surfaces"]
    if discarded:
        # The grown-plane and pairwise-flow normals measure no surface, so a
        # measured point they answered for is left its flat square.
        noun = "surface" if discarded == 1 else "surfaces"
        line += f"; {discarded} measured patch {noun} discarded"
    if report["at_infinity"]:
        line += f"; {report['at_infinity']} at infinity skipped"
    return line
