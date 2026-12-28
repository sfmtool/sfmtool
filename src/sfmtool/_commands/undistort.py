# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Undistort images command."""

from pathlib import Path

import click

from .._cli_utils import timed_command
from ._sfmr_path import check_sfmr_path
from .._undistort_images import undistort_reconstruction_images


def _echo_images(log):
    """The ``on_event`` handler that prints an image's line once it is
    undistorted, for the first three images and then every tenth, as
    ``  [<done>/<total>] <image>: <note>``: the name and note of the phase
    :func:`undistort_reconstruction_images` opens for the image, with the
    count of ``images`` it reports after that phase ends."""
    from ..progress import Event

    finished = None

    def on_event(event: Event) -> None:
        nonlocal finished
        match event:
            case Event.Leave(phase=name, depth=0, note=str(note)):
                finished = f"{name}: {note}"
            case Event.Count(done=done, total=total, unit="images"):
                line, finished = finished, None
                if line is not None and (done <= 3 or done % 10 == 0):
                    log(f"  [{done}/{total}] {line}")

    return on_event


@click.command("undistort")
@timed_command
@click.help_option("--help", "-h")
@click.argument("reconstruction_path", type=click.Path(exists=True))
@click.option(
    "--fit",
    type=click.Choice(["inside", "outside"]),
    default="inside",
    help=(
        "Pinhole fit mode. 'inside' (default) ensures no black borders — all "
        "output pixels are backed by source data. 'outside' ensures no "
        "cropping — all source pixels are included, but borders may be black."
    ),
)
@click.option(
    "--filter",
    "resampling_filter",
    type=click.Choice(["aniso", "bilinear"]),
    default="aniso",
    help=(
        "Resampling filter. 'aniso' (default) uses anisotropic filtering for "
        "higher quality, reducing aliasing in areas of high compression. "
        "'bilinear' is faster but may alias near image edges."
    ),
)
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(),
    default=None,
    help=(
        "Output directory, which must be new or empty. Defaults to "
        "<sfmr_stem>_undistorted/ next to the .sfmr file."
    ),
)
def undistort(
    reconstruction_path,
    fit,
    resampling_filter,
    output_dir,
):
    """Undistort all images in a reconstruction using camera parameters.

    For each image in the reconstruction, this command loads the corresponding
    camera model and undistorts the image to a best-fit pinhole camera with
    square pixels. Produces a full workspace with undistorted images,
    transformed .sift files, and a new .sfmr reconstruction.

    By default, the output workspace is created next to the .sfmr file:
        reconstruction.sfmr -> reconstruction_undistorted/

    A command that searches the source workspace for images leaves out the ones
    of a workspace inside it, so name the output to use its images.

    The output workspace contains:
        .sfm-workspace.json, undistorted images, .sift files, sfmr/undistorted.sfmr

    An output directory that already holds anything is refused before anything
    is written, so no existing file is replaced. To undistort into the directory
    of an earlier run again, delete it first.

    RECONSTRUCTION_PATH must be a sift_files .sfmr file.

    Example:
        sfm undistort reconstruction.sfmr
        sfm undistort reconstruction.sfmr --fit outside
        sfm undistort reconstruction.sfmr -o /tmp/undistorted
    """
    reconstruction_path = Path(reconstruction_path)

    # Validate .sfmr extension
    reconstruction_path = check_sfmr_path(reconstruction_path, "Reconstruction path")

    try:
        from .._sfmtool.reconstruction import SfmrReconstruction
        from ..progress import Progress
        from ..workspace import find_workspace_for_path

        # Load reconstruction
        recon = SfmrReconstruction.load(reconstruction_path)

        # Compute output directory based on .sfmr filename if not specified
        if output_dir is None:
            output_dir = (
                reconstruction_path.parent / f"{reconstruction_path.stem}_undistorted"
            )
        else:
            output_dir = Path(output_dir)

        # The source .sfmr's path relative to its workspace, for the output's
        # metadata
        source_workspace_dir = find_workspace_for_path(reconstruction_path)
        source_sfmr_path = None
        if source_workspace_dir is not None:
            try:
                source_sfmr_path = (
                    reconstruction_path.resolve()
                    .relative_to(source_workspace_dir.resolve())
                    .as_posix()
                )
            except ValueError:
                source_sfmr_path = reconstruction_path.name

        # Undistort all images. It prints its own summary, with the output paths.
        undistort_reconstruction_images(
            recon=recon,
            output_dir=output_dir,
            fit=fit,
            resampling_filter=resampling_filter,
            source_sfmr_path=source_sfmr_path,
            progress=Progress(on_event=_echo_images(click.echo)),
        )

    except Exception as e:
        raise click.ClickException(str(e))
