# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert a pinhole .sfmr reconstruction to a Nerfstudio dataset directory."""

from pathlib import Path

import click

from .._cli_utils import timed_command
from ._sfmr_path import check_sfmr_path
from ._range_options import (
    apply_image_selection,
    parse_image_selection,
    range_options,
    validate_range_options,
)


def _echo_images(log):
    """The ``on_event`` handler that prints each image's line once it is
    placed, as ``  [<done>/<total>] <image>``: the name of the phase
    :func:`export_to_nerfstudio` opens for the image, with the count of
    ``images`` it reports after that phase ends."""
    from ..progress import Event

    finished = None

    def on_event(event: Event) -> None:
        nonlocal finished
        match event:
            case Event.Leave(phase=name, depth=0):
                finished = name
            case Event.Count(done=done, total=total, unit="images"):
                name, finished = finished, None
                if name is not None:
                    log(f"  [{done}/{total}] {name}")

    return on_event


@click.command("to-nerfstudio")
@timed_command
@click.help_option("--help", "-h")
@click.argument("input_sfmr", type=click.Path(exists=True, dir_okay=False))
@click.argument(
    "output_dir",
    type=click.Path(file_okay=False),
    required=False,
    default=None,
)
@click.option(
    "--num-downscales",
    type=click.IntRange(min=0),
    default=3,
    show_default=True,
    help="Number of image pyramid levels (writes images_2/, images_4/, ...). 0 disables.",
)
@click.option(
    "--jpeg-quality",
    type=click.IntRange(min=1, max=100),
    default=95,
    show_default=True,
    help="JPEG quality for downsampled pyramid images.",
)
@click.option(
    "--include-colmap",
    is_flag=True,
    default=False,
    help="Also write a sparse/ directory with COLMAP .bin files.",
)
@range_options
def to_nerfstudio(
    input_sfmr: str,
    output_dir: str | None,
    num_downscales: int,
    jpeg_quality: int,
    include_colmap: bool,
    range_expr: tuple[str, ...],
    filter_points: bool,
):
    """Convert a pinhole .sfmr reconstruction to a Nerfstudio dataset.

    Writes transforms.json, sparse_pc.ply, images/, and pyramid directories
    in the layout that nerfstudio's NerfstudioDataParser accepts. The output
    is directly trainable with `ns-train nerfacto --data <output>`.

    Input cameras must be pinhole (zero distortion). Run `sfm undistort`
    first if your reconstruction has lens distortion.

    OUTPUT_DIR defaults to <input>_nerfstudio/ next to the .sfmr. One that
    already holds anything is refused before anything is written, so no existing
    file is replaced. To export to the directory of an earlier run again, delete
    it first. It is marked with a .sfm-not-photographs file, so that searches for
    photographs leave its copies of the images out.

    Example usage:

    \b
        sfm to-nerfstudio undistorted.sfmr my_dataset/
        sfm to-nerfstudio undistorted.sfmr my_dataset/ -r 10-50
        ns-train nerfacto --data my_dataset/
    """
    from .._sfmtool.reconstruction import SfmrReconstruction
    from .._to_nerfstudio import export_to_nerfstudio
    from ..progress import Progress

    input_path = check_sfmr_path(input_sfmr, "Input path")

    selection = parse_image_selection(range_expr)
    validate_range_options(selection, filter_points)

    if output_dir is None:
        out_path = input_path.parent / f"{input_path.stem}_nerfstudio"
    else:
        out_path = Path(output_dir)

    try:
        recon = SfmrReconstruction.load(input_path)
        if selection.given:
            recon = apply_image_selection(
                recon, selection, filter_points, echo=click.echo, sfmr_path=input_path
            )
    except Exception as e:
        raise click.ClickException(str(e))

    try:
        summary = export_to_nerfstudio(
            recon,
            out_path,
            num_downscales=num_downscales,
            jpeg_quality=jpeg_quality,
            include_colmap=include_colmap,
            progress=Progress(on_event=_echo_images(click.echo)),
        )
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        raise click.ClickException(str(e))

    click.echo(
        f"Wrote nerfstudio dataset to {summary['output_dir']}: "
        f"{summary['image_count']} images, {summary['point_count']} points, "
        f"{'single' if summary['single_camera'] else 'multi'}-camera, "
        f"{summary['num_downscales']} pyramid levels"
        + (", + sparse/" if summary["include_colmap"] else "")
    )
