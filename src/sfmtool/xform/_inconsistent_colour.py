# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``sfm xform --clear-inconsistent-colour`` step.

It runs ``SfmrReconstruction.clear_inconsistent_colour``, reading the
workspace's photographs, and prints its report. The binding owns every rule;
the step formats the report. See
``specs/cli/reconstruction/xform/clear-inconsistent-colour-command.md`` and
``specs/core/reconstruction/clear-inconsistent-colour.md``.
"""

from .._sfmtool.reconstruction import SfmrReconstruction

# Each not-judged reason of the report as the summary words it.
_NOT_JUDGED_PHRASES = {
    "image_not_calibrated": "image not calibrated",
    "no_photograph": "no photograph",
    "no_patch": "no patch frame",
    "point_constrained": "point held or ranged",
    "too_few_calibrated_views": "too few calibrated views",
    "no_texel_read": "no texel read",
}

# Each reference outcome of the report as the summary words it.
_REFERENCE_PHRASES = {
    "replaced_by_unflagged": "replaced by a view with no flagged texel",
    "replaced_by_least_flagged": "replaced by the least flagged view",
    "replaced_by_not_judged": "replaced by a view not judged",
    "kept": "kept",
    "no_reference": "left with no reference",
}


class ClearInconsistentColourTransform:
    """Clear inconsistent colour (``SfmrReconstruction.clear_inconsistent_colour``):
    find the texels where one view of a point differs in colour from what the
    point's other views agree on, through the colour model, and retire the
    observations of the views that differ over too much of their patch. It
    writes no visibility bit.

    ``options`` are the binding's keyword arguments; one not given takes the
    binding's default, and the binding refuses a value out of its range.
    Requires an ``embedded_patches`` reconstruction (enforced by
    ``apply_transforms``) whose colour model calibrates an image.
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(self, **options):
        self.options = options

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        from .._progress import _StageEcho
        from ..patches import ImagePyramidSet
        from ..progress import Progress

        # Ask the binding whether the step can run before the photographs are
        # decoded: a colour model with no calibrated image is refused. The
        # step's messages start with its name, so they are raised as they are.
        refusal = recon.clear_inconsistent_colour_refusal
        if refusal:
            raise ValueError(refusal)
        images = ImagePyramidSet.read(recon, cache=cache)
        # The run's stages are printed as they start and end, with the count
        # of points every few seconds, and Ctrl-C stops it.
        echo = _StageEcho(print, own_units=True)
        try:
            out, report = recon.clear_inconsistent_colour(
                images, progress=Progress(on_event=echo), **self.options
            )
        finally:
            echo.stop()
        for line in _summary(report, recon.observation_count):
            print(line)
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        return "Clear inconsistent colour"


def _plural(count: int, word: str) -> str:
    """``count`` and ``word``, with an ``s`` for any count but one."""
    return f"{count} {word}{'' if count == 1 else 's'}"


def _summary(report: dict, observation_count: int) -> list[str]:
    """The ``xform`` summary of the step's report: the bar and the minimum
    region and what they were read from, the views judged and what was
    decided for them, the directions of the flagged views, the views not
    judged and why, the points whose reference view was flagged and what
    became of it, and the points dropped."""
    min_region = report["min_region_texels"]
    pairs = report["null_pair_count"]
    if report["null"] == "near_identical_pairs":
        source = (
            f"read from {_plural(report['null_view_count'], 'null view')} of "
            f"{_plural(pairs, 'near-identical pair')}"
        )
    else:
        source = (
            f"read from {_plural(report['null_view_count'], 'view')} against "
            f"their consensus, with {_plural(pairs, 'near-identical pair')}, "
            "too few to read them from"
        )
    floors = (
        "noise floors fitted"
        if report["noise_floors_fitted"]
        else "noise floors not fitted, too few compared texels"
    )
    lines = [
        f"  Bar {report['bar']:.2f}, minimum region "
        f"{_plural(min_region, 'texel')}, {source}; {floors}"
    ]
    term = report["view_direction_term"]
    if term is not None and not term["point_count"]:
        lines.append("  View-direction term at no point")
    elif term is not None:
        lines.append(
            f"  View-direction term at {_plural(term['point_count'], 'point')}: "
            f"coefficients spread by {term['coefficient_spread_stops']:.2f} stops, "
            f"common leftover {term['leftover_common_stops']:.3f} stops"
        )
    c = report["counts"]
    lines.append(
        f"  Judged {c['judged']} of {_plural(observation_count, 'view')}: "
        f"{c['clean']} clean, {c['kept_whole']} kept whole, {c['retired']} retired"
    )
    if c["flagged"]:
        lines.append(
            f"  Flagged {_plural(c['flagged'], 'view')}: {c['brighter']} brighter, "
            f"{c['darker']} darker, {c['chroma']} mostly chroma"
        )
    if c["not_judged_total"]:
        reasons = ", ".join(
            f"{_NOT_JUDGED_PHRASES[name]} {count}"
            for name, count in c["not_judged"].items()
            if count
        )
        lines.append(
            f"  Not judged: {_plural(c['not_judged_total'], 'view')} ({reasons})"
        )
    outcomes = report["reference_change_outcomes"]
    if len(outcomes):
        names = report["reference_outcome_names"]
        parts = ", ".join(
            f"{_REFERENCE_PHRASES[name]} {int((outcomes == code).sum())}"
            for code, name in enumerate(names)
            if (outcomes == code).any()
        )
        lines.append(
            f"  Reference view flagged: {_plural(len(outcomes), 'point')} ({parts})"
        )
    dropped = len(report["dropped_points"])
    if dropped:
        lines.append(
            f"  Dropped {_plural(dropped, 'point')} left with fewer than two "
            "observations"
        )
    if report["remade"] == "cleared":
        lines.append(
            "  Stored bitmaps dropped, and the readings of the points given another "
            "reference view cleared: an image has no photograph"
        )
    if not report["changed"]:
        lines.append("  Nothing changed")
    return lines
