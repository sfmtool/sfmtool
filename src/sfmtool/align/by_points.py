# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Point-based alignment for SfM reconstructions."""

from .core import AlignmentResult
from .._sfmtool.analysis import align_by_points
from .._sfmtool.reconstruction import SfmrReconstruction


def estimate_alignment_from_points(
    source_recon: SfmrReconstruction,
    targets: list[tuple[SfmrReconstruction, list[tuple[int, int]]]],
) -> AlignmentResult:
    """Estimate the similarity transform onto ``targets`` from corresponding 3D points.

    ``targets`` holds ``(target_recon, shared_images)`` rows, every target in
    the same coordinate frame, with ``shared_images`` the
    ``(source image index, target image index)`` pairs of the source's images
    with that target's. The correspondences come from
    ``sfmtool.analysis.align_by_points``: each reconstruction's tracks are
    triangulated again through the other's cameras, a track seen in only one
    shared image is placed on the other's patch squares, and the
    correspondences of all targets are fitted together by a robust,
    uncertainty-weighted similarity.

    Returns:
        AlignmentResult with the transform from the source to the targets'
        frame. Beside it: ``n_point_correspondences`` and ``n_inliers``,
        ``inlier_share``, ``point_rms_error`` (the inliers' RMS residual in
        the targets' units, each weighted by its correspondence's precision as
        the fit weights it), ``normalised_rms`` (the RMS of the inliers'
        residuals over their expected spread at one pixel of noise per ray,
        what the fit minimises),
        ``warnings`` (sentences, each a sign that the reconstructions differ by
        more than a similarity), ``n_point_correspondences_per_target``,
        ``point_correspondence_errors_per_target`` (why a target with none has
        none, ``None`` otherwise) and ``targets``, the binding's dict per
        target.

    Raises:
        ValueError: when no target gives a correspondence, or the
            correspondences cannot fix a similarity.
    """
    fit = align_by_points(source_recon, targets)
    result = AlignmentResult(
        source_id="source",
        target_id="target",
        transform=fit["transform"],
        matches=[],
    )
    result.total_rms_error = fit["rms"]
    result.point_rms_error = fit["rms"]
    result.normalised_rms = fit["normalised_rms"]
    result.n_point_correspondences = fit["correspondences"]
    result.n_inliers = fit["inliers"]
    result.inlier_share = fit["inlier_share"]
    result.warnings = fit["warnings"]
    result.targets = fit["targets"]
    result.n_point_correspondences_per_target = [
        t["correspondences"] for t in fit["targets"]
    ]
    result.point_correspondence_errors_per_target = [
        t["none_reason"] for t in fit["targets"]
    ]
    return result


def _describe_tracks(tracks: dict) -> str:
    """One side's tracks carried into the other, as a phrase."""
    text = f"{tracks['kept']} of {tracks['tracks']} tracks"
    if tracks["one_image_tracks"]:
        if tracks["one_image_without_patch_frames"]:
            text += (
                f", {tracks['one_image_tracks']} seen in one shared image "
                "not placed (no patch frames)"
            )
        else:
            text += (
                f", {tracks['one_image_resolved']} of "
                f"{tracks['one_image_tracks']} seen in one shared image"
            )
    return text


def estimate_alignment_from_points_with_logging(
    source_recon: SfmrReconstruction,
    targets: list[tuple[SfmrReconstruction, list[tuple[int, int]]]],
    target_labels: list[str],
    verbose: bool = True,
) -> AlignmentResult:
    """Estimate alignment with progress logging.

    Wrapper around estimate_alignment_from_points that provides
    detailed logging for CLI usage. ``target_labels`` names each of
    ``targets`` in that log. Each warning is printed, in yellow, whether or
    not ``verbose`` is set.
    """
    import click

    if verbose:
        click.echo("  Cross-triangulating the tracks...")

    result = estimate_alignment_from_points(source_recon=source_recon, targets=targets)

    if verbose:
        for label, target, error in zip(
            target_labels,
            result.targets,
            result.point_correspondence_errors_per_target,
        ):
            reason = f" ({error})" if error is not None else ""
            click.echo(
                f"    With {label}: {target['correspondences']}{reason}; source "
                f"{_describe_tracks(target['source_tracks'])}; target "
                f"{_describe_tracks(target['target_tracks'])}"
            )
        click.echo(
            f"    Found {result.n_point_correspondences} point correspondences, "
            f"{result.n_inliers} inliers ({result.inlier_share * 100:.1f}%)"
        )
        click.echo(
            f"    Weighted RMS: {result.point_rms_error:.4f}, "
            f"normalised RMS: {result.normalised_rms:.2f}"
        )
    for warning in result.warnings:
        click.echo(click.style(f"    WARNING: {warning}", fg="yellow", bold=True))

    return result
