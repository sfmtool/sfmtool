# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Camera-motion analysis command."""

from pathlib import Path

import click

from .._cli_utils import timed_command
from .._sequences import sequences_of_files, skipped_images_message
from ._range_options import (
    echo_left_out,
    find_images,
    parse_image_selection,
    range_option,
    resolve_list_images,
)
from ..workspace import PHOTOGRAPH_EXTENSIONS
from .._output_directory import make_picture_directory
from ._output_path import OutputFile, PictureDirectory


@click.command("motion")
@timed_command
@click.help_option("--help", "-h")
@click.argument("paths", nargs=-1, type=click.Path(exists=True))
@range_option(
    "A range expression of file numbers to use from the input directories.",
    on="paths",
)
@click.option(
    "--initial-stride",
    type=click.IntRange(min=1),
    default=1,
    metavar="N",
    help="Initial stride for adaptive sampling. Default: 1.",
)
@click.option(
    "--min-stride",
    type=click.IntRange(min=1),
    default=1,
    metavar="N",
    help="Minimum stride. Default: 1.",
)
@click.option(
    "--max-stride",
    type=click.IntRange(min=2),
    default=32,
    metavar="N",
    help="Maximum stride. Default: 32.",
)
@click.option(
    "--no-adaptive",
    is_flag=True,
    default=False,
    help="Disable adaptive stride adjustment. Keep the stride fixed.",
)
@click.option(
    "--save-flow-dir",
    type=PictureDirectory(),
    default=None,
    help="Directory to save optical flow color images: a new or empty one, which "
    "is marked with a .sfm-not-photographs file so that searches for photographs "
    "leave it out, or one that is marked already.",
)
@click.option(
    "--json",
    "json_path",
    type=OutputFile(),
    default=None,
    help="Write a machine-readable JSON report of the analysis to this path.",
)
def motion(
    paths,
    range_expr,
    initial_stride,
    min_stride,
    max_stride,
    no_adaptive,
    save_flow_dir,
    json_path,
):
    """Analyze camera motion in image sequences or reconstructions for discontinuities.

    Input can be image paths/directories (analyzes frame-to-frame optical flow)
    or a single .sfmr file (analyzes camera motion with flow cross-check).

    \b
    Image sequence mode:
        Detects numbered sequences among the images of each directory, then uses
        adaptive-stride optical flow to find discontinuities within each sequence.

    \b
    Examples:
        sfm motion images/
        sfm motion images/ --initial-stride 16
        sfm motion images/ -r 1-100
        sfm motion -r walk1_sharp
    """
    from ..motion.image_sequence import analyze_image_sequence

    selection = parse_image_selection(range_expr)
    range_expr = selection.range_expr
    if selection.list_name is not None and paths:
        raise click.UsageError(
            "A named image list replaces the image paths; give paths, a .sfmr "
            "file or a list, not more than one." + selection.list_note()
        )
    if not paths and selection.list_name is None:
        raise click.UsageError(
            "Must provide image paths, directories, or a .sfmr file."
        )

    # Check if input is a .sfmr file
    if selection.list_name is None and len(paths) == 1 and paths[0].endswith(".sfmr"):
        from ..motion.recon_discontinuity import analyze_reconstruction
        from ..motion.report import (
            reconstruction_results_to_json,
            write_report,
        )
        from .._sfmtool.reconstruction import SfmrReconstruction

        sfmr_path = Path(paths[0])
        recon = SfmrReconstruction.load(sfmr_path)

        numbers = None
        if range_expr:
            from .._sfmtool.reconstruction import RangeExpr

            numbers = set(RangeExpr(range_expr))

        results = analyze_reconstruction(recon, range_numbers=numbers)
        if json_path and results:
            report = reconstruction_results_to_json(results)
            write_report(Path(json_path), report)
        return

    # Image sequence mode
    if selection.list_name is not None:
        found = resolve_list_images(selection, extensions=PHOTOGRAPH_EXTENSIONS)
    else:
        numbers = None
        if range_expr:
            from .._sfmtool.reconstruction import RangeExpr

            numbers = RangeExpr(range_expr)

        found = find_images(paths, extensions=PHOTOGRAPH_EXTENSIONS, numbers=numbers)
    image_paths = found.paths
    if not image_paths:
        raise click.ClickException("No image files found in the provided paths.")

    echo_left_out(found.left_out)
    sequences, outside = sequences_of_files(image_paths)
    if not sequences:
        raise click.ClickException(
            "No numbered sequences detected in the provided images. "
            "Discontinuity analysis requires a numbered sequence of at least "
            "three images in one directory."
        )

    click.echo(
        f"Found {sum(len(seq.images) for seq in sequences)} images in "
        f"{len(sequences)} sequence(s)"
    )
    if outside:
        click.echo(skipped_images_message(outside))

    if save_flow_dir:
        try:
            make_picture_directory(Path(save_flow_dir))
        except (OSError, ValueError) as e:
            raise click.ClickException(str(e)) from None

    image_sequence_results: list[dict] = []

    for seq in sequences:
        click.echo(f"\nAnalyzing sequence: {seq.pattern} ({len(seq.images)} frames)")

        seq_results = analyze_image_sequence(
            list(seq.images.values()),
            frame_numbers=list(seq.images),
            initial_stride=initial_stride,
            min_stride=min_stride,
            max_stride=max_stride,
            adaptive=not no_adaptive,
            save_flow_dir=Path(save_flow_dir) if save_flow_dir else None,
            sequence_name=seq.name,
        )
        image_sequence_results.append(
            {"pattern": seq.pattern, "name": seq.name, "results": seq_results}
        )

    if json_path and image_sequence_results:
        from ..motion.report import (
            image_sequence_results_to_json,
            write_report,
        )

        report = image_sequence_results_to_json(image_sequence_results)
        write_report(Path(json_path), report)
