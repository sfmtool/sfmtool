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

import math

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
        # are rendered at. Refuse a model with no joint calibration to
        # calibrate against before the photographs are decoded, naming the
        # step that gives it one.
        uncalibrated = self.images == "uncalibrated"
        if uncalibrated and recon.colour_model["calibration"] is None:
            raise ValueError(
                "--calibrate-colour-model: images=uncalibrated calibrates images "
                "against a joint calibration, and the colour model has no "
                "calibrated image; run `sfm xform --calibrate-colour-model` first"
            )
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
        model = recon.colour_model
        if recon.colour_model_is_identity:
            print("  No colour model to drop")
            return recon
        calibrated = int((model["image_status"] == 1).sum())
        # A camera has a curve where its coefficients are not all 0 and its
        # covered radius is past the centre: a covered radius of 0 holds the
        # curve at its value at the centre, which is no vignetting.
        coefficients = model["camera_vignetting_rgb_r2_r4_r6"].any(axis=(1, 2))
        curves = int(
            (coefficients & (model["camera_vignetting_covered_radii"] > 0)).sum()
        )
        out = recon.drop_colour_model()
        print(
            f"  Dropped the colour model: {calibrated} of {recon.image_count} images "
            f"were calibrated and {curves} of {recon.camera_count} cameras had a "
            "vignetting curve"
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
    lines = [
        f"  Calibrated {calibrated} of {len(names)} images from "
        f"{report['point_count']} points and {report['observation_count']} "
        f"observations in {report['rounds']} rounds"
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
    calibrated and why, against the leftover they were judged by."""
    outcomes = report["image_outcomes"]
    fitted = report["newly_calibrated"] + report["not_calibrated"]
    leftover = report["held_out_leftover_stops_rgb"]
    if fitted == 0:
        return [f"  Every one of the {len(names)} images is calibrated already"]
    lines = [
        f"  Calibrated {report['newly_calibrated']} of {fitted} images that were not "
        f"calibrated, against the leftover {_stops(leftover)} stops; "
        f"{report['already_calibrated']} were calibrated already"
    ]
    errors = report["image_record_standard_errors_stops_rgb"]
    views = report["image_observation_counts"]
    newly = [
        f"{names[i]} ({views[i]} views)"
        for i, o in enumerate(outcomes)
        if o == "newly_calibrated"
    ]
    if newly:
        lines.append(f"  Newly calibrated: {_images(newly)}")
    left = [
        f"{names[i]} ({_why_not(errors[i], views[i], leftover)})"
        for i, o in enumerate(outcomes)
        if o == "not_calibrated"
    ]
    if left:
        lines.append(f"  Left not calibrated: {_images(left)}")
    return lines


def _why_not(errors, views: int, leftover) -> str:
    """Why an image was left not calibrated, in the report's figures: no
    record was fitted, since none of its views could be compared with
    calibrated views, or its record's standard error is not below the
    leftover, named in the channel where it is furthest above it. No
    standard error is below a leftover of 0, so that channel is the
    furthest above."""
    if views == 0 or not all(math.isfinite(e) for e in errors):
        return "no view that can be compared with calibrated views"
    worst = max(
        range(3),
        key=lambda c: errors[c] / leftover[c] if leftover[c] else math.inf,
    )
    return (
        f"standard error {errors[worst]:.3f} stops in {'RGB'[worst]}, "
        f"not below {leftover[worst]:.3f}"
    )
