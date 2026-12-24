# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep a subset of a reconstruction's points and observations.

Implements ``sfm xform --select-points COUNT[,KEY=VALUE...]``. See
``specs/cli/reconstruction/xform/select-points-command.md``; the selection is
``SfmrReconstruction.select_point_subset`` and the subset value
``SfmrReconstruction.filter_observations_by_mask``.
"""

from .._sfmtool.reconstruction import SfmrReconstruction


# The share of the kept points the per-image top-up may take before the step
# warns that the subset's distribution has moved. The spec's § "Output" gives
# the measurement behind it.
_COVERAGE_WARNING_SHARE = 0.05


class SelectPointsFilter:
    """Keep at most ``count`` points, taken in a random or spread order.

    ``per_image`` caps each image's observations, ``min_per_image`` is the
    floor an image is topped up to (when ``None``, the binding's default: 20,
    or ``per_image`` where that is lower), and
    ``order`` is ``"random"`` or ``"spread"``, fixed by ``seed``.
    """

    def __init__(
        self,
        count: int,
        per_image: int | None = None,
        min_per_image: int | None = None,
        order: str = "random",
        seed: int = 0,
    ):
        self.count = count
        self.per_image = per_image
        self.min_per_image = min_per_image
        self.order = order
        self.seed = seed

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        floor = {}
        if self.min_per_image is not None:
            floor["min_observations_per_image"] = self.min_per_image
        subset = recon.select_point_subset(
            self.count,
            max_observations_per_image=self.per_image,
            order=self.order,
            seed=self.seed,
            **floor,
        )
        print(
            f"  Kept {subset['points_kept']} of {subset['points_eligible']} "
            f"eligible points ({subset['points_kept_for_coverage']} for image "
            f"coverage, {subset['infinity_points_kept']} of "
            f"{subset['infinity_points_eligible']} at infinity) and "
            f"{subset['observations_kept']} of {recon.observation_count} "
            "observations"
        )
        kept = subset["points_kept"]
        for_coverage = subset["points_kept_for_coverage"]
        if kept and for_coverage >= _COVERAGE_WARNING_SHARE * kept:
            print(
                f"  Warning: {for_coverage} of the {kept} kept points "
                f"({100 * for_coverage / kept:.0f}%) were taken to give images "
                "their minimum observations. Those points lean toward long "
                "tracks, which can shift the subset's track lengths and "
                "reprojection errors away from the whole's; pass "
                "min_per_image=0 where the distribution matters."
            )
        below = subset["images_below_minimum"]
        if len(below):
            names = recon.image_names
            listed = ", ".join(names[i] for i in below[:5])
            more = f" and {len(below) - 5} more" if len(below) > 5 else ""
            print(
                f"  {len(below)} images have fewer observations than the "
                f"per-image minimum to give: {listed}{more}"
            )
        from .._progress import _poll_counts

        # Every few seconds, the images read or the points scored so far.
        with _poll_counts(print) as progress:
            return recon.filter_observations_by_mask(
                subset["keep_point"], subset["keep_observation"], progress=progress
            )

    def description(self) -> str:
        parts = [f"Select {self.count} points in {self.order} order (seed {self.seed})"]
        if self.per_image is not None:
            parts.append(f"at most {self.per_image} observations per image")
        if self.min_per_image is not None:
            parts.append(f"at least {self.min_per_image} per image")
        return ", ".join(parts)
