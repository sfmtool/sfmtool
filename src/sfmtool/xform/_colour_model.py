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
    every camera with no vignetting curve, and no calibration record. Reads
    no files.
    """

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        if recon.colour_model_is_identity:
            print("  No colour model to drop")
            return recon
        out, dropped = recon.drop_colour_model()
        images, cameras = recon.image_count, recon.camera_count
        calibrated = dropped["calibrated_images"]
        curves = dropped["cameras_with_vignetting"]
        print(
            f"  Dropped the colour model: {calibrated} of {images} "
            f"image{'' if images == 1 else 's'} "
            f"{'was' if calibrated == 1 else 'were'} calibrated and {curves} of "
            f"{cameras} camera{'' if cameras == 1 else 's'} had a vignetting curve"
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


def _joint_summary(report: dict, names: list[str]) -> list[str]:
    """The ``xform`` summary of a joint calibration's report: the images
    calibrated, the held-out leftover per channel with its common and
    chromatic parts, the rounds, which cameras keep a vignetting curve and to
    what radius, and the images left not calibrated."""
    calibrated = report["calibrated_image_count"]
    images, points = len(names), report["point_count"]
    observations, rounds = report["observation_count"], report["rounds"]
    lines = [
        f"  Calibrated {calibrated} of {images} image{'' if images == 1 else 's'} "
        f"from {points} point{'' if points == 1 else 's'} and {observations} "
        f"observation{'' if observations == 1 else 's'} in {rounds} "
        f"round{'' if rounds == 1 else 's'}"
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
        f"chromatic {report['held_out_leftover_chromatic_stops']:.3f})"
    )
    keeps = report["camera_keeps_vignetting"]
    radii = report["camera_covered_radii"]
    curves = [
        f"camera {k} to radius {radii[k]:.2f}" for k in range(len(keeps)) if keeps[k]
    ]
    lines.append(
        "  Vignetting kept: " + (", ".join(curves) if curves else "by no camera")
    )
    left = [n for n, c in zip(names, report["image_calibrated"]) if not c]
    if left:
        lines.append(f"  Left not calibrated: {_images(left)}")
    return lines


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
        f"{_stops(report['held_out_leftover_stops_rgb'])} stops; {already} "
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


def _reason(reason: dict) -> str:
    """One entry of a report's ``not_calibrated_reasons`` as a phrase."""
    if reason["reason"] == "no_comparable_view":
        return "no view that can be compared with calibrated views"
    return (
        f"standard error {reason['standard_error_stops']:.3f} stops in "
        f"{reason['channel']}, not below {reason['held_out_leftover_stops']:.3f}"
    )
