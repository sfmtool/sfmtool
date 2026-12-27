# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""SIFT feature extraction command."""

import os
import textwrap
from pathlib import Path
from typing import Callable

import click

from .._cli_utils import timed_command
from .._path_summary import summarize_path_list
from .._filenames import (
    expand_paths,
    group_by_directory,
    is_sift_drawing,
    sift_drawing_name,
)
from .._sfmtool.reconstruction import RangeExpr
from .._workspace import load_workspace_config
from ..workspace import PHOTOGRAPH_EXTENSIONS, find_workspace_for_path
from ._range_options import parse_image_selection, range_option, resolve_list_images
from ..sift.file import get_used_features_from_reconstruction
from ..sift.extract import SiftExtractionError, image_files_to_sift_files
from ..sift.draw import draw_sift_features


def _drawing_paths(
    filenames: list[Path], draw_output_dir: Path
) -> list[tuple[Path, Path]]:
    """Each image with the path its drawing is written to: the name
    `sift_drawing_name` gives, under the image's directory relative to the
    deepest directory that holds every image."""
    return [
        (
            image_path,
            draw_output_dir.joinpath(*parts, sift_drawing_name(image_path.name)),
        )
        for parts, image_paths in group_by_directory(filenames).items()
        for image_path in image_paths
    ]


def _draw_images(
    drawings: list[tuple[Path, Path]], draw: Callable[[Path, Path], None]
) -> list[Path]:
    """Call `draw` with each image and its drawing's path, report each image
    that fails on stderr, and return the images that did.

    An image whose drawing would replace one drawn before it is not drawn. The
    file system decides whether two names that differ only in letter case are
    one file, since that depends on the directory and not only on the platform.
    """
    failed: list[Path] = []
    drawn: dict[str, list[Path]] = {}
    for image_path, output_path in drawings:
        same_name = drawn.setdefault(os.path.realpath(output_path).casefold(), [])
        try:
            if output_path.exists() and any(map(output_path.samefile, same_name)):
                raise ValueError(
                    f"its drawing would replace {output_path}, drawn from an "
                    "image whose path differs only in letter case"
                )
            draw(image_path, output_path)
            same_name.append(output_path)
        except FileNotFoundError as e:
            click.echo(f"Error: {e}", err=True)
            failed.append(image_path)
        except Exception as e:
            click.echo(f"Error processing {image_path}: {e}", err=True)
            failed.append(image_path)
    return failed


@click.command("sift")
@timed_command
@click.help_option("--help", "-h")
@click.argument("paths", nargs=-1, type=click.Path(exists=True))
@click.option(
    "--extract",
    "-e",
    "extract_flag",
    is_flag=True,
    help="Extract features from the specified image files.",
)
@click.option(
    "--draw",
    "-d",
    "draw_output_dir",
    type=click.Path(file_okay=False),
    help="Draw SIFT features with ellipses on copies of the images, in this "
    "directory. The drawing of frame_01.jpg is frame_01.sift.jpg. Images of "
    "several directories are drawn in subdirectories named as theirs are below "
    "the deepest directory that holds them all.",
)
@click.option(
    "--filter-sfm",
    "filter_sfm_path",
    type=click.Path(exists=True),
    help="Only draw features used in this .sfmr reconstruction file (only with --draw).",
)
@range_option(
    "A range expression of file numbers to use from the input directories.",
    on="paths",
)
@click.option(
    "--num-threads",
    "-t",
    type=int,
    default=-1,
    help="Number of threads for feature extraction (default: -1 uses all available cores)",
)
@click.option(
    "--tool",
    type=click.Choice(["colmap", "opencv", "sfmtool"], case_sensitive=False),
    default=None,
    help="Feature extraction tool. If not specified, uses workspace configuration.",
)
@click.option(
    "--dsp/--no-dsp",
    "domain_size_pooling",
    default=None,
    help="Enable/disable domain size pooling (requires --tool colmap; default: disabled). "
    "In workspace mode, DSP comes from the workspace configuration.",
)
def sift(
    paths,
    extract_flag,
    draw_output_dir,
    filter_sfm_path,
    range_expr,
    num_threads,
    tool,
    domain_size_pooling,
):
    """Extract SIFT features and visualize .sift feature files.

    Use `sfm inspect <FILE.sift>` to inspect a feature file.
    """
    # Count how many modes are active
    active_modes = sum([extract_flag, draw_output_dir is not None])
    if active_modes != 1:
        raise click.UsageError("Exactly one of --extract or --draw must be specified.")

    # Validate --filter-sfm is only used with --draw
    if filter_sfm_path and not draw_output_dir:
        raise click.UsageError("--filter-sfm can only be used with --draw mode.")

    selection = parse_image_selection(range_expr)
    range_expr = selection.range_expr
    if selection.list_name is not None and paths:
        raise click.UsageError(
            "A named image list replaces the image paths; give paths or a list, "
            "not both." + selection.list_note()
        )

    if draw_output_dir:
        draw_output_dir = Path(draw_output_dir)
    if filter_sfm_path:
        filter_sfm_path = Path(filter_sfm_path)

    extensions = PHOTOGRAPH_EXTENSIONS
    if selection.list_name is not None:
        listed = resolve_list_images(
            selection, extensions=extensions, leave_out_drawings=True
        )
        filenames = listed.paths
        left_out = listed.drawings_left_out
        given = f"Given {selection.describe_list()}"
    else:
        # Default to the current directory when no paths are given
        if not paths:
            paths = (".",)
        paths = [Path(p) for p in paths]

        # A drawing named directly may be a photograph that only looks like one,
        # so it is never left out without a message.
        named_files = [p for p in paths if not p.is_dir()]
        if draw_output_dir:
            for path in named_files:
                if is_sift_drawing(path):
                    raise click.UsageError(
                        f"{path} is named as a drawing of `sfm sift --draw`, with "
                        ".sift before the extension, and drawings are not drawn "
                        "again. Give the image it was drawn from."
                    )

        numbers = None
        if range_expr:
            numbers = RangeExpr(range_expr)

        # Convert any directories into lists of image paths for processing
        found = expand_paths(paths, extensions=extensions, numbers=numbers)
        named = {os.path.normcase(os.path.abspath(p)) for p in named_files}
        filenames = [
            f
            for f in found
            if not is_sift_drawing(f) or os.path.normcase(os.path.abspath(f)) in named
        ]
        left_out = len(found) - len(filenames)
        if found and not filenames:
            raise click.UsageError(
                f"The {len(found)} image file(s) in the provided directories are "
                "all drawings of `sfm sift --draw`, named with .sift before the "
                "extension. Give the images they were drawn from."
            )
        given = f"Given {len(paths)} path(s) to process"

    # Validate we have files to process
    if not filenames:
        raise click.UsageError(
            "There were no image files to process in the provided directories."
        )

    left_out_line = (
        f"Left out {left_out} drawing(s) of `sfm sift --draw`, named with .sift "
        "before the extension"
    )

    # Validate CLI arguments before mode branching
    if domain_size_pooling is not None and tool is None:
        raise click.UsageError(
            "--dsp/--no-dsp can only be used with --tool. "
            "To change DSP settings, reinitialize the workspace with 'sfm ws init --dsp'."
        )

    # Determine feature tool and options based on CLI vs workspace
    tool_from_cli = tool is not None
    feature_prefix_dir = None

    if tool_from_cli:
        if domain_size_pooling is not None and tool.lower() != "colmap":
            raise click.UsageError(
                f"The --dsp/--no-dsp option is only supported for COLMAP, not {tool}"
            )

        if tool.lower() == "colmap":
            from ..sift.extract_colmap import get_colmap_feature_options

            dsp = domain_size_pooling if domain_size_pooling is not None else False
            feature_options = get_colmap_feature_options(domain_size_pooling=dsp)
        elif tool.lower() == "sfmtool":
            from ..sift.extract_sfmtool import get_default_sfmtool_feature_options

            feature_options = get_default_sfmtool_feature_options()
        else:  # opencv
            from ..sift.extract_opencv import get_default_opencv_feature_options

            feature_options = get_default_opencv_feature_options()
    else:
        # Workspace mode: detect workspace and use its configuration
        absolute_paths = [os.path.abspath(f) for f in filenames]
        common_parent = Path(os.path.commonpath(absolute_paths))
        if common_parent.is_file():
            common_parent = common_parent.parent

        workspace_dir = find_workspace_for_path(common_parent)
        if workspace_dir is None:
            raise click.ClickException(
                f"No workspace found for images at {common_parent}. "
                "Either:\n"
                "  1. Initialize a workspace with 'sfm ws init', or\n"
                "  2. Specify --tool explicitly"
            )

        try:
            config = load_workspace_config(workspace_dir)
        except RuntimeError as e:
            raise click.ClickException(str(e))
        tool = config["feature_tool"]
        feature_options = config["feature_options"]
        feature_prefix_dir = config["feature_prefix_dir"]

        click.echo(f"Using workspace: {workspace_dir}")
        click.echo(f"  Feature tool: {tool}")

    if extract_flag:
        click.echo(f"{given}, expanded to {len(filenames)} filename(s):")
        click.echo(textwrap.indent(summarize_path_list(filenames), "  "))
        if left_out:
            click.echo(left_out_line)

        try:
            image_files_to_sift_files(
                filenames,
                num_threads=num_threads,
                feature_tool=tool,
                feature_options=feature_options,
                feature_prefix_dir=feature_prefix_dir,
            )
        except SiftExtractionError as e:
            raise click.ClickException(str(e))

    elif draw_output_dir:
        try:
            draw_output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise click.ClickException(f"Could not create {draw_output_dir}: {e}")

        click.echo(f"{given}, expanded to {len(filenames)} filename(s)")
        if left_out:
            click.echo(left_out_line)

        # Load reconstruction once if --filter-sfm was specified
        filter_recon = None
        if filter_sfm_path:
            from sfmtool._sfmtool.reconstruction import SfmrReconstruction

            filter_recon = SfmrReconstruction.load(filter_sfm_path)

        def draw(image_path, output_path):
            feature_indices = None
            if filter_recon:
                feature_indices = get_used_features_from_reconstruction(
                    filter_recon, image_path
                )
                if len(feature_indices) == 0:
                    click.echo(
                        f"Warning: {image_path} not found in reconstruction "
                        f"or has no features used",
                        err=True,
                    )

            draw_sift_features(
                image_path,
                output_path,
                feature_indices=feature_indices,
                feature_tool=tool,
                feature_options=feature_options,
                ignore_workspace=tool_from_cli,
            )

        failed = _draw_images(_drawing_paths(filenames, draw_output_dir), draw)

        click.echo(
            f"\nDrew {len(filenames) - len(failed)} of {len(filenames)} images "
            f"in {draw_output_dir}"
        )
        if failed:
            output_root = Path(os.path.realpath(draw_output_dir))
            inside = sum(
                Path(os.path.realpath(f)).is_relative_to(output_root) for f in failed
            )
            if inside:
                click.echo(
                    f"{inside} of the images that were not drawn are in "
                    f"{draw_output_dir} itself. sfmtool 0.4.1 and earlier gave a "
                    "drawing its photograph's own name; if these are such "
                    "drawings, move them out of the searched directories.",
                    err=True,
                )
            raise click.exceptions.Exit(1)
