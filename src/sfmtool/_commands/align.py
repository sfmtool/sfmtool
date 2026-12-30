# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Align reconstructions command."""

from pathlib import Path

import click

from .._cli_utils import timed_command
from ._sfmr_path import check_sfmr_path
from .._workspace import Version1WorkspaceError
from ..align.multi import align_command


@click.command("align")
@timed_command
@click.help_option("--help", "-h")
@click.argument("reference_sfmr", type=click.Path(exists=True), required=True)
@click.argument(
    "align_sfmr_paths", nargs=-1, type=click.Path(exists=True), required=True
)
@click.option(
    "--output-dir",
    "-o",
    "output_dir",
    type=click.Path(file_okay=False),
    help="Output directory for aligned reconstructions (required)",
    required=True,
)
@click.option(
    "--method",
    type=click.Choice(["cameras", "points"], case_sensitive=False),
    default="points",
    help="Alignment method: points (default) uses corresponding 3D points, cameras uses camera poses",
)
@click.option(
    "--confidence",
    type=click.FloatRange(0.0, 1.0),
    default=0.7,
    help="Confidence threshold for image matches (camera method only, default: 0.7)",
)
def align(
    reference_sfmr,
    align_sfmr_paths,
    output_dir,
    method,
    confidence,
):
    """Align multiple .sfmr reconstructions.

    This command aligns ALIGN_SFMR files to the REFERENCE_SFMR coordinate frame.
    The reference file and all aligned files are saved to OUTPUT_DIR, each under
    its own file name. No file there is replaced: when one of those names exists,
    or two inputs have the same name, the command stops before it aligns anything.

    Two alignment methods are available:
    - points (default): Aligns using corresponding 3D points: each reconstruction's
      tracks are triangulated again through the other's cameras, and a robust,
      uncertainty-weighted similarity is fitted to them.

    - cameras: Aligns using matched camera positions and orientations.

    REFERENCE_SFMR is the reconstruction that defines the reference coordinate frame.
    ALIGN_SFMR_PATHS are the reconstructions to align to the reference frame.

    All files must be .sfmr files.

    If any reconstruction cannot be aligned, the command names it with the
    reason and exits with status 1; the reference and the reconstructions that
    were aligned are still saved.

    Examples:

        sfm align reference.sfmr recon1.sfmr -o aligned/

        sfm align reference.sfmr recon1.sfmr -o aligned/ --method cameras
    """
    if len(align_sfmr_paths) < 1:
        raise click.UsageError("Need at least 1 reconstruction to align to reference")

    reference_path = check_sfmr_path(reference_sfmr, "Reference path")

    align_paths = [check_sfmr_path(p, "Reconstruction path") for p in align_sfmr_paths]

    output_dir = Path(output_dir)

    # Only the failures the inputs can cause become a one-line error: an input
    # that cannot be read or holds data the alignment refuses, or a version 1
    # workspace, and memory running out, as a save raises it. Anything else is a
    # fault in the code and keeps its traceback.
    try:
        align_command(
            reference_path=reference_path,
            align_paths=align_paths,
            output_dir=output_dir,
            method=method,
            confidence=confidence,
        )
    except (ValueError, OSError, MemoryError, Version1WorkspaceError) as e:
        raise click.ClickException(str(e))
