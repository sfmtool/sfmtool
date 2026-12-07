# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Retire every observation a finer observation covers in the same image.

Implements ``sfm xform --prune-covered-observations[=KEY=VALUE,...]``. See
``specs/cli/reconstruction/xform/prune-covered-observations-command.md``; the
operation is ``EditedReconstruction.prune_covered_observations``
(``specs/core/reconstruction/prune-covered-observations.md``).
"""

from .._sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction


class PruneCoveredObservationsTransform:
    """Retire the observations finer ones cover, and drop the points left with
    fewer than ``min_observations``.

    Each option left ``None`` takes the binding's default.
    """

    def __init__(
        self,
        footprint_fraction: float | None = None,
        ratio: float | None = None,
        min_fine_radius_px: float | None = None,
        min_observations: int | None = None,
    ):
        self.options = {
            name: value
            for name, value in (
                ("footprint_fraction", footprint_fraction),
                ("ratio", ratio),
                ("min_fine_radius_px", min_fine_radius_px),
                ("min_observations", min_observations),
            )
            if value is not None
        }

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        pruned, report = EditedReconstruction(recon).prune_covered_observations(
            **self.options
        )
        retired = report["observations_before"] - report["observations_after"]
        dropped = report["points_before"] - report["points_after"]
        line = (
            f"  Retired {retired} of {report['observations_before']} observations "
            f"and dropped {dropped} of {report['points_before']} points"
        )
        notes = []
        if report["protected_rows_spared"]:
            notes.append(
                f"{report['protected_rows_spared']} observations of ranged or "
                "held points spared"
            )
        if report["degenerate_rows"]:
            notes.append(
                f"{report['degenerate_rows']} observations with no usable footprint"
            )
        if notes:
            line += f" ({'; '.join(notes)})"
        print(line)
        if not report["changed"]:
            return recon
        return pruned.materialize()[0]

    def description(self) -> str:
        if not self.options:
            return "Prune covered observations"
        settings = ", ".join(f"{k}={v}" for k, v in self.options.items())
        return f"Prune covered observations ({settings})"
