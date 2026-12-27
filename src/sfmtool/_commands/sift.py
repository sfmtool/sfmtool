# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""SIFT feature extraction command."""

import os
import textwrap
from pathlib import Path

import click

from .._cli_utils import timed_command
from .._path_summary import summarize_path_list
from .._filenames import expand_paths, group_by_directory
from .._sfmtool.reconstruction import RangeExpr
from .._workspace import load_workspace_config
from ..workspace import PHOTOGRAPH_EXTENSIONS, find_workspace_for_path
from ._range_options import parse_image_selection, range_option, resolve_list_images
from ..sift.file import (
    get_sift_path_for_image,
    get_used_features_from_reconstruction,
)
from ..sift.extract import SiftExtractionError, image_files_to_sift_files
from ..sift.draw import draw_sift_features


def _file_key(path: Path) -> str:
    """The real path of `path` without regard to letter case, which every name
    of one file shares, and which two files can share too."""
    return os.path.realpath(path).casefold()


def _same_file_among(path: Path, files: dict[str, list[Path]]) -> Path | None:
    """The file of `files`, which are grouped by `_file_key`, that writing
    `path` would replace, or None.

    The file system decides whether two names that differ only in letter case
    are one file, since that depends on the directory and not only on the
    platform.
    """
    if not path.exists():
        return None
    for other in files.get(_file_key(path), []):
        if other.exists() and path.samefile(other):
            return other
    return None


def _drawing_paths(
    filenames: list[Path], draw_output_dir: Path
) -> list[tuple[Path, Path]]:
    """Each image with the path its drawing is written to: its own name, under
    its directory relative to the deepest directory that holds every image.

    Raises a `click.UsageError` when a drawing would replace one of the images.
    """
    drawings = [
        (image_path, draw_output_dir.joinpath(*parts, image_path.name))
        for parts, image_paths in group_by_directory(filenames).items()
        for image_path in image_paths
    ]
    images: dict[str, list[Path]] = {}
    for image_path in filenames:
        images.setdefault(_file_key(image_path), []).append(image_path)
    for image_path, output_path in drawings:
        replaced = _same_file_among(output_path, images)
        if replaced is not None:
            raise click.UsageError(
                f"The drawing of {image_path} would replace the image {replaced}. "
                "Nothing was drawn; give --draw a directory that does not hold "
                "the images."
            )
    return drawings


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
    type=click.Path(),
    help="Draw SIFT features with ellipses on copies of the images, in this "
    "directory. Images of several directories are drawn in subdirectories named "
    "as theirs are below the deepest directory that holds them all.",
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
        filenames = resolve_list_images(selection, extensions=extensions).paths
        given = f"Given {selection.describe_list()}"
    else:
        # Default to the current directory when no paths are given
        if not paths:
            paths = (".",)
        paths = [Path(p) for p in paths]

        numbers = None
        if range_expr:
            numbers = RangeExpr(range_expr)

        # Convert any directories into lists of image paths for processing
        filenames = expand_paths(paths, extensions=extensions, numbers=numbers)
        given = f"Given {len(paths)} path(s) to process"

    # Validate we have files to process
    if not filenames:
        raise click.UsageError(
            "There were no image files to process in the provided directories."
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
        draw_output_dir.mkdir(parents=True, exist_ok=True)

        click.echo(f"{given}, expanded to {len(filenames)} filename(s)")

        if not filenames:
            raise click.UsageError(
                "There were no image files to process in the provided directories."
            )

        # Load reconstruction once if --filter-sfm was specified
        filter_recon = None
        if filter_sfm_path:
            from sfmtool._sfmtool.reconstruction import SfmrReconstruction

            filter_recon = SfmrReconstruction.load(filter_sfm_path)

        # A search of a directory that holds the output directory also finds the
        # drawings of an earlier run, which have no `.sift` file. Keeping them
        # would change the deepest directory that holds the images, and with it
        # where the drawings go.
        output_root = Path(os.path.realpath(draw_output_dir))

        def in_output_dir(path):
            return Path(os.path.realpath(path)).is_relative_to(output_root)

        if paths and not any(in_output_dir(p) for p in paths):
            kept = [
                f
                for f in filenames
                if not in_output_dir(f)
                or get_sift_path_for_image(
                    f,
                    feature_tool=tool,
                    feature_options=feature_options,
                    ignore_workspace=tool_from_cli,
                ).exists()
            ]
            if kept and len(kept) < len(filenames):
                click.echo(
                    f"Left out {len(filenames) - len(kept)} image(s) in "
                    f"{draw_output_dir} that have no .sift file"
                )
                filenames = kept

        drawn: dict[str, list[Path]] = {}
        for image_path, output_path in _drawing_paths(filenames, draw_output_dir):
            try:
                earlier = _same_file_among(output_path, drawn)
                if earlier is not None:
                    click.echo(
                        f"Error: {image_path} was not drawn: its drawing would "
                        f"replace {earlier}, drawn from another image whose path "
                        "differs only in letter case",
                        err=True,
                    )
                    continue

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
                drawn.setdefault(_file_key(output_path), []).append(output_path)
            except FileNotFoundError as e:
                click.echo(f"Error: {e}", err=True)
            except Exception as e:
                click.echo(f"Error processing {image_path}: {e}", err=True)

        click.echo(f"\nAll visualizations saved to: {draw_output_dir}")
