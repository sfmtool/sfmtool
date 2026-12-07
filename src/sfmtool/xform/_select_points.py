# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep a subset of a reconstruction's points and observations.

Implements ``sfm xform --select-points COUNT[,KEY=VALUE...]``. See
``specs/cli/reconstruction/xform/select-points-command.md``; the selection is
``SfmrReconstruction.select_point_subset`` and the subset value
``SfmrReconstruction.filter_observations_by_mask``.
"""

from .._sfmtool.reconstruction import SfmrReconstruction


class SelectPointsFilter:
    """Keep at most ``count`` points, taken in a random or spread order.

    ``per_image`` caps each image's observations, ``min_per_image`` is the
    floor an image is topped up to (the binding's default when ``None``), and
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
        below = subset["images_below_minimum"]
        if len(below):
            names = recon.image_names
            listed = ", ".join(names[i] for i in below[:5])
            more = f" and {len(below) - 5} more" if len(below) > 5 else ""
            print(
                f"  {len(below)} images have fewer observations than the "
                f"per-image minimum to give: {listed}{more}"
            )
        return recon.filter_observations_by_mask(
            subset["keep_point"], subset["keep_observation"]
        )

    def description(self) -> str:
        parts = [f"Select {self.count} points in {self.order} order (seed {self.seed})"]
        if self.per_image is not None:
            parts.append(f"at most {self.per_image} observations per image")
        if self.min_per_image is not None:
            parts.append(f"at least {self.min_per_image} per image")
        return ", ".join(parts)
