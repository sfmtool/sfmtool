# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Filling surface gaps as an ``sfm xform`` operation.

``FillSurfaceGapsTransform`` adds a patch, measured from the workspace's
source images, between each pair of neighbouring measured patches that look
like one surface and overlap little, through
``sfmtool.bench.fill_surface_gaps``. It moves and removes nothing. See
``specs/cli/reconstruction/xform/fill-surface-gaps-command.md`` and
``specs/core/bench/fill-surface-gaps.md``.
"""

import json
from pathlib import Path

from .._sfmtool.reconstruction import SfmrReconstruction


class FillSurfaceGapsTransform:
    """Add a fill-in between each pair of neighbouring measured patches, once.

    One call of ``sfmtool.bench.fill_surface_gaps``, which owns the rule, the
    defaults and the ranges of the settings: each setting left ``None`` takes
    the binding's default. ``report``, a path, is where the run's report is
    written as JSON. Requires an ``embedded_patches`` reconstruction (enforced
    by ``apply_transforms``) that holds patch surfaces.
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(
        self,
        keypoint_sigma_px: float | None = None,
        noise_bar_sigmas: float | None = None,
        max_size_ratio: float | None = None,
        min_separation: float | None = None,
        max_separation: float | None = None,
        min_shared_share: float | None = None,
        max_slope_difference: float | None = None,
        min_views: int | None = None,
        min_included_share: float | None = None,
        settled_half_extents: float | None = None,
        max_fits: int | None = None,
        colour_reading: bool | None = None,
        report: str | Path | None = None,
    ):
        self.options = {
            name: value
            for name, value in (
                ("keypoint_sigma_px", keypoint_sigma_px),
                ("noise_bar_sigmas", noise_bar_sigmas),
                ("max_size_ratio", max_size_ratio),
                ("min_separation", min_separation),
                ("max_separation", max_separation),
                ("min_shared_share", min_shared_share),
                ("max_slope_difference", max_slope_difference),
                ("min_views", min_views),
                ("min_included_share", min_included_share),
                ("settled_half_extents", settled_half_extents),
                ("max_fits", max_fits),
                ("colour_reading", colour_reading),
            )
            if value is not None
        }
        self.report = None if report is None else Path(report)

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        from .._progress import _StageEcho
        from .._sfmtool.bench import fill_surface_gaps
        from ..patches import ImagePyramidSet
        from ..progress import Event, Progress

        # Refuse a value with no patch surfaces before the photographs are
        # read, naming the steps that make and measure them.
        if recon.patch_surface_status is None:
            raise ValueError(
                "--fill-surface-gaps: the reconstruction holds no patch "
                "surface; run `sfm xform --to-patch-surfaces --refine-normals` "
                "first, which converts it to patch surfaces and measures them"
            )
        images = ImagePyramidSet.read(recon, cache=cache)
        # The run's stages are printed as they start and end, with the count
        # of pairs or sites every few seconds. Its closing message, which it
        # reports before its last stage ends, is kept and printed after the
        # stages, as the first line of the summary. Ctrl-C stops the run: the
        # binding runs Python's signal handlers while it waits, and raises
        # their KeyboardInterrupt.
        echo = _StageEcho(print, own_units=True)
        messages = []

        def on_event(event):
            match event:
                case Event.Message(depth=0, text=text):
                    messages.append(f"  {text}")
                case _:
                    echo(event)

        try:
            out, report = fill_surface_gaps(
                recon, images, **self.options, progress=Progress(on_event=on_event)
            )
        except (ValueError, OverflowError) as e:
            # OverflowError is a count too large for the binding's integer.
            raise ValueError(f"--fill-surface-gaps: {e}") from e
        finally:
            echo.stop()
        for line in messages + _summary(report):
            print(line)
        if self.report is not None:
            self.report.parent.mkdir(parents=True, exist_ok=True)
            self.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"  Report of {len(report['sites'])} sites written to: {self.report}")
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        if not self.options:
            return "Fill surface gaps"
        settings = ", ".join(f"{k}={v}" for k, v in self.options.items())
        return f"Fill surface gaps ({settings})"


def _counts(counts: dict) -> str:
    """The non-zero counts of a report's dict as ``3 too close, 1 crease``, in
    the dict's order, with each name's underscores as spaces."""
    return ", ".join(
        f"{count} {name.replace('_', ' ')}" for name, count in counts.items() if count
    )


def _summary(report: dict) -> list[str]:
    """The ``xform`` summary lines that follow the run's own closing message.

    That message, which the run reports through its ``Progress``, gives the
    fill-ins written, the sites, the candidate pairs and how many fill-ins
    agree with both neighbours. These lines add the pairs refused and the
    sites dropped, by reason, and the points that could be no neighbour; a
    line whose counts are all zero is left out.
    """
    lines = []
    refused = _counts(report["refusals"])
    if refused:
        lines.append(f"  Pairs refused: {refused}")
    dropped = _counts(report["drops"])
    if dropped:
        lines.append(f"  Sites dropped: {dropped}")
    skipped = _counts(
        {
            "at_infinity": report["points_at_infinity"],
            "with_no_measured_patch_surface": report["unmeasured_points"],
        }
    )
    if skipped:
        lines.append(f"  Points that are no neighbour: {skipped}")
    return lines
