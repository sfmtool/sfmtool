# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``sfm xform`` steps that calibrate a reconstruction's colour model and
drop it.

``--calibrate-colour-model`` runs ``SfmrReconstruction.calibrate_colour_model``
(a joint calibration, the default) or, with ``images=uncalibrated``,
``SfmrReconstruction.calibrate_uncalibrated_images``, reading the workspace's
photographs; ``--drop-colour-model`` runs
``SfmrReconstruction.drop_colour_model``. The bindings own every rule; these
steps print their reports. See
``specs/cli/reconstruction/xform/calibrate-colour-model-command.md``,
``specs/cli/reconstruction/xform/drop-colour-model-command.md`` and
``specs/core/reconstruction/colour-model.md``.
"""

from .._sfmtool.reconstruction import SfmrReconstruction

# The values of --calibrate-colour-model's ``images`` key: which images a
# calibration fits.
CALIBRATE_COLOUR_MODEL_IMAGES = ("all", "uncalibrated")

# The most image names a summary line lists before it gives the rest as a count.
_LISTED_IMAGES = 10

# What the line of a joint calibration's rounds adds where the fit on every
# point ended on the most rounds allowed without meeting its tolerance.
_NOT_CONVERGED_ROUNDS = ", the most allowed, without meeting the tolerance"


class CalibrateColourModelTransform:
    """Calibrate the colour model from the reconstruction's own tracks.

    With ``images="all"`` (the default) a joint calibration fits every image's
    record and every camera's vignetting together and replaces the model
    (``SfmrReconstruction.calibrate_colour_model``). With
    ``images="uncalibrated"`` only the images the model holds as not
    calibrated are fitted, against the records of the last joint calibration,
    which stay as they are (``SfmrReconstruction.calibrate_uncalibrated_images``).
    Each runs at the binding's default settings. Requires an
    ``embedded_patches`` reconstruction (enforced by ``apply_transforms``)
    with patch frames.
    """

    # Precondition checked per-step by `apply_transforms` (see `_apply.py`).
    required_feature_source = "embedded_patches"
    # `apply_transforms` passes these steps the run's photograph cache.
    reads_photographs = True

    def __init__(self, images: str = "all"):
        if images not in CALIBRATE_COLOUR_MODEL_IMAGES:
            raise ValueError(
                f"images must be one of {CALIBRATE_COLOUR_MODEL_IMAGES}, got {images!r}"
            )
        self.images = images

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        from .._progress import _StageEcho
        from ..patches import ImagePyramidSet
        from ..progress import Progress

        # An embedded_patches reconstruction, which `apply_transforms` has
        # checked this one is, holds the patch frames and keypoints the views
        # are rendered at. Ask the binding whether the images not calibrated
        # can be calibrated before the photographs are decoded.
        uncalibrated = self.images == "uncalibrated"
        refusal = uncalibrated and recon.calibrate_uncalibrated_images_refusal
        if refusal:
            raise ValueError(f"--calibrate-colour-model: {refusal}")
        images = ImagePyramidSet.read(recon, cache=cache)
        # The run's stages are printed as they start and end, with the count
        # of points every few seconds, and Ctrl-C stops it: the binding runs
        # Python's signal handlers while it waits, and raises their
        # KeyboardInterrupt.
        echo = _StageEcho(print, own_units=True)
        try:
            if uncalibrated:
                out, report = recon.calibrate_uncalibrated_images(
                    images, progress=Progress(on_event=echo)
                )
            else:
                out, report = recon.calibrate_colour_model(
                    images, progress=Progress(on_event=echo)
                )
        except ValueError as e:
            raise ValueError(f"--calibrate-colour-model: {e}") from e
        finally:
            echo.stop()
        names = recon.image_names
        lines = (
            _uncalibrated_summary(report, names)
            if uncalibrated
            else _joint_summary(report, names)
        )
        for line in lines:
            print(line)
        return out

    def description(self) -> str:
        # Also the operation name in the precondition error.
        if self.images == "uncalibrated":
            return "Calibrate colour model (the images not calibrated)"
        return "Calibrate colour model (every image)"


class DropColourModelTransform:
    """Reset the colour model to the identity model
    (``SfmrReconstruction.drop_colour_model``): every image not calibrated,
    every camera with no vignetting curve and no response, and no
    calibration record. Reads no files.
    """

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        if recon.colour_model_is_identity:
            print("  No colour model to drop")
            return recon
        out, dropped = recon.drop_colour_model()
        images, cameras = recon.image_count, recon.camera_count
        calibrated = dropped["calibrated_images"]
        curves = dropped["cameras_with_vignetting"]
        responses = dropped["cameras_with_response"]
        print(
            f"  Dropped the colour model: {calibrated} of {images} "
            f"image{'' if images == 1 else 's'} "
            f"{'was' if calibrated == 1 else 'were'} calibrated, {curves} of "
            f"{cameras} camera{'' if cameras == 1 else 's'} had a vignetting curve "
            f"and {responses} had a calibrated response"
        )
        return out

    def description(self) -> str:
        return "Drop colour model"


def _images(names: list[str]) -> str:
    """``names`` joined by commas, the first ``_LISTED_IMAGES`` of them, with
    the rest as a count."""
    listed = ", ".join(names[:_LISTED_IMAGES])
    rest = len(names) - _LISTED_IMAGES
    return f"{listed} and {rest} more" if rest > 0 else listed


def _stops(values) -> str:
    """Three per-channel figures in stops as ``R 0.086, G 0.075, B 0.113``."""
    return ", ".join(f"{c} {v:.3f}" for c, v in zip("RGB", values))


def _levels(values) -> str:
    """Three per-channel figures in stored levels as ``R 5.5, G 5.4, B 6.2``."""
    return ", ".join(f"{c} {v:.1f}" for c, v in zip("RGB", values))


def _joint_summary(report: dict, names: list[str]) -> list[str]:
    """The ``xform`` summary of a joint calibration's report: the images
    calibrated, the held-out leftover per channel in stops, with its common
    and chromatic parts, and in stored levels, the points with a
    view-direction term, the rounds, which cameras keep
    a vignetting curve and to what radius, the cameras with data that keep
    none, and why, which cameras' responses are calibrated, to what level and
    with what ``log2_response`` there, the cameras with data whose responses
    are not, and why, and the images left not calibrated. Where the fit on
    every point ended on the most rounds allowed without meeting its
    tolerance, the line of the rounds says so."""
    calibrated = report["calibrated_image_count"]
    images, points = len(names), report["point_count"]
    observations, rounds = report["observation_count"], report["rounds"]
    lines = [
        f"  Calibrated {calibrated} of {images} image{'' if images == 1 else 's'} "
        f"from {points} point{'' if points == 1 else 's'} and {observations} "
        f"observation{'' if observations == 1 else 's'} in {rounds} "
        f"round{'' if rounds == 1 else 's'}"
        + ("" if report["converged"] else _NOT_CONVERGED_ROUNDS)
    ]
    if calibrated == 0:
        lines.append(
            "  No image's record is determined by the data; the colour model is "
            "the identity model"
        )
        return lines
    lines.append(
        f"  Held-out leftover: {_stops(report['held_out_leftover_stops_rgb'])} stops "
        f"(common {report['held_out_leftover_common_stops']:.3f}, "
        f"chromatic {report['held_out_leftover_chromatic_stops']:.3f}); "
        f"{_levels(report['held_out_leftover_levels_rgb'])} stored levels"
    )
    lines.append(
        f"  View-direction terms: {_view_direction_terms(report['view_direction_term'], points)}"
    )
    keeps = report["camera_keeps_vignetting"]
    radii = report["camera_covered_radii"]
    curves = [
        f"camera {k} to radius {radii[k]:.2f}" for k in range(len(keeps)) if keeps[k]
    ]
    lines.append(
        "  Vignetting kept: " + (", ".join(curves) if curves else "by no camera")
    )
    # A camera with no data had nothing to fit, so it is not listed.
    not_kept = [
        f"camera {k} ({_vignetting_reason(reason)})"
        for k, reason in enumerate(report["camera_vignetting_reasons"])
        if reason is not None and reason["reason"] != "no_data"
    ]
    if not_kept:
        lines.append("  Vignetting not kept: " + ", ".join(not_kept))
    calibrated_responses = report["camera_response_calibrated"]
    levels = report["camera_response_covered_levels"]
    gains = report["camera_response_log2_gains_at_covered_levels"]
    responses = [
        f"camera {k} to stored level {levels[k]:.0f}, {gains[k]:.2f} stops there"
        for k in range(len(calibrated_responses))
        if calibrated_responses[k]
    ]
    lines.append(
        "  Response calibrated: "
        + (", ".join(responses) if responses else "by no camera")
    )
    # A camera with no data had nothing to fit, so it is not listed.
    not_calibrated = [
        f"camera {k} ({_response_reason(reason)})"
        for k, reason in enumerate(report["camera_response_reasons"])
        if reason is not None and reason["reason"] != "no_data"
    ]
    if not_calibrated:
        lines.append("  Response not calibrated: " + ", ".join(not_calibrated))
    left = [n for n, c in zip(names, report["image_calibrated"]) if not c]
    if left:
        lines.append(f"  Left not calibrated: {_images(left)}")
    return lines


def _view_direction_terms(figures: dict | None, points: int) -> str:
    """How many of the ``points`` used have a view-direction term, and what is
    left of a view's brightness about its point's level with the terms and
    without them, from a joint report's ``view_direction_term``."""
    if figures is None:
        return "at no point"
    return (
        f"at {figures['point_count']} of {points} points, leftover "
        f"{figures['leftover_stops']:.3f} stops with them and "
        f"{figures['leftover_without_term_stops']:.3f} without"
    )


def _uncalibrated_summary(report: dict, names: list[str]) -> list[str]:
    """The ``xform`` summary of a calibration of the images not calibrated:
    how many were newly calibrated and which, and which were left not
    calibrated and why, as the report's ``not_calibrated_reasons`` says,
    against the leftover they were judged by."""
    outcomes = report["image_outcomes"]
    fitted = report["newly_calibrated"] + report["not_calibrated"]
    already = report["already_calibrated"]
    if fitted == 0:
        if len(names) == 1:
            return ["  The one image is calibrated already"]
        return [f"  Every one of the {len(names)} images is calibrated already"]
    lines = [
        f"  Calibrated {report['newly_calibrated']} of {fitted} "
        f"image{'' if fitted == 1 else 's'} that {'was' if fitted == 1 else 'were'} "
        f"not calibrated, against the leftover "
        f"{report['held_out_leftover_common_stops']:.3f} common and "
        f"{report['held_out_leftover_chromatic_stops']:.3f} chromatic stops; {already} "
        f"{'was' if already == 1 else 'were'} calibrated already"
    ]
    views = report["image_observation_counts"]
    newly = [
        f"{names[i]} ({views[i]} view{'' if views[i] == 1 else 's'})"
        for i, o in enumerate(outcomes)
        if o == "newly_calibrated"
    ]
    if newly:
        lines.append(f"  Newly calibrated: {_images(newly)}")
    left = [
        f"{names[i]} ({_reason(reason)})"
        for i, reason in enumerate(report["not_calibrated_reasons"])
        if reason is not None
    ]
    if left:
        lines.append(f"  Left not calibrated: {_images(left)}")
    return lines


def _vignetting_reason(reason: dict) -> str:
    """One entry of a joint report's ``camera_vignetting_reasons``, for a
    camera with data, as a phrase."""
    if reason["reason"] == "not_converged":
        return (
            "not converged: a fit of its curve did not meet the tolerance in "
            "the rounds allowed"
        )
    # Infinite standard errors are those of a camera whose photographs fall
    # in too few of the jackknife's groups to read them from.
    if reason["standard_errors_stops_rgb"][0] == float("inf"):
        return (
            "not determined: its views are in fewer than four groups of "
            "photographs, too few to tell a curve from none"
        )
    return (
        f"not determined: its curve is not told from none, p {reason['p']:.3f}, "
        f"not under the {reason['max_p']:g} needed"
    )


def _response_reason(reason: dict) -> str:
    """One entry of a joint report's ``camera_response_reasons``, for a
    camera with data, as a phrase."""
    name = reason["reason"]
    if name == "not_converged":
        return (
            "not converged: a fit of its response did not meet the tolerance in "
            "the rounds allowed"
        )
    if name == "not_increasing":
        return (
            "not increasing: the curve of a fit of its response is not strictly "
            "increasing, so two stored levels would stand for one light"
        )
    if name == "not_better":
        return (
            f"not better: held-out leftover {reason['levels_with']:.2f} stored "
            f"levels with the response, not below {reason['levels_without']:.2f} "
            "without"
        )
    # An infinite standard error is that of a camera whose photographs fall
    # in too few of the jackknife's groups to read one from.
    if reason["coefficient_standard_error"] == float("inf"):
        return (
            "not determined: its views are in fewer than three groups of "
            "photographs, too few for a standard error"
        )
    return (
        f"not determined: its coefficient is {reason['z']:.2f} standard errors "
        f"from zero, under the {reason['min_z']:g} needed"
    )


def _reason(reason: dict) -> str:
    """One entry of a report's ``not_calibrated_reasons`` as a phrase."""
    if reason["reason"] == "no_comparable_view":
        return "no view that can be compared with calibrated views"
    part = {"exposure_offset": "exposure offset", "channel_offsets": "channel offsets"}
    return (
        f"standard error {reason['standard_error_stops']:.3f} stops of its "
        f"{part[reason['part']]}, not below {reason['held_out_leftover_stops']:.3f}"
    )
