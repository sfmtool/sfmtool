# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Normal refinement as an ``sfm xform`` operation.

``RefineNormalsTransform`` turns each finite point's patch to the normal one of
the normal ops finds, the masked-plane normal by default, through
``sfmtool.bench.refine_normals``, reading the workspace's source images. It
removes no point and moves no centre and no keypoint. See
``specs/cli/reconstruction/xform/refine-normals-command.md`` and
``specs/core/bench/refine-normals.md``.
"""

from .._progress import _poll_count
from .._sfmtool.bench import parse_normal_text
from .._sfmtool.reconstruction import SfmrReconstruction


class RefineNormalsTransform:
    """Turn every finite point's patch to the normal a normal op finds.

    ``normal`` is the op and its settings in the text form ``--refine-normals``
    takes, ``[OP][,KEY=VALUE]...``, the masked-plane normal at its defaults
    when empty. Each point is put through the op's bench step and *Commit* with
    every observation kept (``sfmtool.bench.refine_normals``), so a turned
    point gets a new normal, patch frame, colour and readings, and a new bitmap
    where the reconstruction stores bitmaps; in a reconstruction that holds
    patch surfaces, the masked-plane normal also gives it the patch surface it
    measured. Requires an ``embedded_patches`` reconstruction (enforced by
    ``apply_transforms``).
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(self, normal: str = ""):
        # `{"op": ..., "params": {...}}` with the settings the text gives, as
        # the binding takes it.
        self.normal = parse_normal_text(normal)
        op = self.normal["op"]
        given = [part for part in (p.strip() for p in normal.split(",")) if part]
        self._text = ",".join(given if given[:1] == [op] else [op, *given])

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
                    recon, images, normal=self.normal, progress=progress
                )
        except ValueError as e:
            raise ValueError(f"--refine-normals: {e}") from e
        print(_summary(report, self.normal["op"]))
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        return f"Refine normals ({self._text})"


def _summary(report: dict, op: str) -> str:
    """The one-line ``xform`` summary of a refinement's report.

    The figures after the turned count and the reasons a normal was left
    unchanged are those of the step ``op`` names. The measured patch surfaces the
    step discarded are counted where there are any.
    """
    line = f"  Turned {report['turned']} of {report['read']} normals"
    separator = ", "
    if op == "masked_plane_normal":
        if report["turned"]:
            # A point reports its surface only where the reconstruction
            # holds patch surfaces.
            measured = (
                f"; {report['measured_surfaces']} with a measured patch surface"
                if any("surface" in p for p in report["points"])
                else ""
            )
            # A point reports how it was read; only the colour reading reads
            # one by colour.
            by_colour = sum(p.get("read_by_colour", False) for p in report["points"])
            read = f"; {by_colour} read by colour" if by_colour else ""
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°; "
                f"{report['grown_plane_only']} with no masked fit{measured}{read})"
            )
        line += f"; left unchanged: {report['no_masked_fit']} with no plane found"
    elif op == "pairwise_flow_normal":
        if report["turned"]:
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°; "
                f"{report['single_pair']} from a single pair)"
            )
        line += (
            f"; left unchanged: {report['undetermined']} undetermined, "
            f"{report['unstable']} unstable"
        )
    elif op == "grown_plane_normal":
        if report["turned"]:
            agreement = report["mean_agreement"]
            agreement_text = "n/a" if agreement is None else f"{agreement:.2f}"
            line += (
                f" (median turn {report['median_turn_deg']:.1f}°, "
                f"mean agreement {agreement_text}; "
                f"{report['low_confidence']} low-confidence)"
            )
        line += (
            f"; left unchanged: {report['none_joined']} no view joined, "
            f"{report['weak_turn']} large turn on weak evidence"
        )
    else:
        if report["turned"]:
            line += f" (median turn {report['median_turn_deg']:.1f}°)"
        line += "; left unchanged: "
        if op == "grid_plane_normal":
            line += (
                f"{report['undetermined']} undetermined, {report['unstable']} unstable"
            )
        else:
            # The finite-difference normal turns every point it does not
            # refuse, so it has no reasons of its own.
            separator = ""
    line += f"{separator}{report['kept']} refused or with no bitmap"
    discarded = report["discarded_surfaces"]
    if discarded:
        # Only the masked-plane normal measures a surface, so a measured point
        # another step answered for is left its flat square.
        noun = "surface" if discarded == 1 else "surfaces"
        line += f"; {discarded} measured patch {noun} discarded"
    if report["at_infinity"]:
        line += f"; {report['at_infinity']} at infinity skipped"
    return line
