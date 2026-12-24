# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Expanding the views of every track as an ``sfm xform`` operation.

``ExpandTrackViewsTransform`` adds to each point's track an observation in
every image that sees the point's patch and that the track's thresholds take
in, through ``sfmtool.bench.expand_track_views``, reading the workspace's
source images. It removes and moves no observation, and moves no point. See
``specs/cli/reconstruction/xform/expand-track-views-command.md`` and
``specs/core/bench/expand-track-views.md``.
"""

from .._progress import _poll_count
from .._sfmtool.bench import parse_expand_track_views_text
from .._sfmtool.reconstruction import SfmrReconstruction


class ExpandTrackViewsTransform:
    """Add to every track the images that see its point's patch.

    ``settings`` is the op's settings in the text form
    ``--expand-track-views`` takes, ``[KEY=VALUE][,KEY=VALUE]...``, the
    defaults when empty. Each point is put through the bench's geometry
    search, evaluation and *Commit* with every observation kept
    (``sfmtool.bench.expand_track_views``), so a point that gains an
    observation gets a longer track and new readings. Requires an
    ``embedded_patches`` reconstruction (enforced by ``apply_transforms``).
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(self, settings: str = ""):
        # The op's params with every setting, as the binding takes them.
        self.params = parse_expand_track_views_text(settings)
        self._text = ",".join(
            part for part in (p.strip() for p in settings.split(",")) if part
        )

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        from .._sfmtool.bench import expand_track_views
        from ..patches import ImagePyramidSet

        # Refuse a value with no patch frames before the photographs are
        # decoded, naming the step that builds them.
        if recon.patches is None:
            raise ValueError(
                "reconstruction has no patch frames to project; expected "
                "embedded_patches (run `sfm xform --to-embedded-patches` first)"
            )
        images = ImagePyramidSet.read(recon, cache=cache)
        print(
            f"  Expanding the track views of {recon.point_count} points "
            f"across {recon.image_count} images..."
        )
        # The run echoes its count of points every few seconds, and Ctrl-C
        # stops it: the binding runs Python's signal handlers while it waits,
        # and raises their KeyboardInterrupt.
        try:
            with _poll_count(print, recon.point_count, unit="points") as progress:
                out, report = expand_track_views(
                    recon, images, params=self.params, progress=progress
                )
        except ValueError as e:
            raise ValueError(f"--expand-track-views: {e}") from e
        print(_summary(report))
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        if not self._text:
            return "Expand track views"
        return f"Expand track views ({self._text})"


def _summary(report: dict) -> str:
    """The one-line ``xform`` summary of an expansion's report: the
    observations added and the points that gained one, out of the points
    searched and the candidates the sources admitted, then the points
    skipped, by reason, where there are any."""
    line = (
        f"  Added {report['added']} observations to {report['expanded']} of "
        f"{report['searched']} points ({report['candidates']} candidates)"
    )
    skipped = ", ".join(
        f"{count} {name.replace('_', ' ')}"
        for name, count in report["skipped"].items()
        if count
    )
    if skipped:
        line += f"; skipped: {skipped}"
    return line
