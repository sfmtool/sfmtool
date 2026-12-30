# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Epipolar geometry visualization command."""

import os
import posixpath
from pathlib import Path

import click

from .._cli_utils import timed_command
from .._filenames import picture_paths
from .._feature_source import require_sift_files
from .._output_directory import (
    make_picture_directory,
    require_new_or_empty_directory,
)
from .._sequences import list_images
from ._sfmr_path import check_sfmr_path
from ..visualization._epipolar_display import draw_epipolar_visualization
from ..workspace import file_number_span, image_name_order, number_from_filename
from .._sfmr_naming import get_image_hint_message
from .._sfmtool.reconstruction import SfmrReconstruction
from .._workspace import (
    Version1WorkspaceError,
    image_names_like,
    require_version_2_workspace,
)
from ._output_path import OutputImage


def resolve_image_name(image_input: str, recon) -> str:
    """The name of the one image of `recon` that `image_input` gives.

    The first of these that matches any image decides, and a `\\` counts as
    a `/` throughout:

    1. The whole image name.
    2. For an integer, the file number.
    3. For a path with a directory, the image whose place in the workspace it
       leads to from the current directory. A file that is there and is no
       image of `recon` is an error.
    4. The image names that end with `image_input`, unless it has a `.` or `..`
       component, which makes it a path from the current directory.
    5. For a path that leads out of the workspace, the longest image name with
       a directory that it ends with.

    Steps 4 and 5 compare whole path components, so a directory in
    `image_input` that is not the image's never matches it.

    Args:
        image_input: The image as typed, such as "images/frame_01.jpg",
            "frame_01.jpg" or "1"
        recon: The SfmrReconstruction to search in

    Raises:
        click.ClickException: If the step that decides matches several images,
            listing them, or if no image matches
    """
    image_names = recon.image_names
    given = image_input.replace("\\", "/")
    if given in image_names:
        return given

    try:
        file_number = int(image_input)
    except ValueError:
        pass
    else:
        return _image_with_number(file_number, image_names)

    names = []
    if "/" in given:
        names = _workspace_relative_names(given, recon.workspace_dir)
        for name in names:
            matches = image_names_like(name, image_names)
            if matches:
                return _only_match(f"Image '{image_input}'", matches)
        if names and os.path.isfile(given):
            raise click.ClickException(get_image_hint_message(recon, image_input))

    end = "/" + posixpath.normpath(given)
    matches = [name for name in image_names if f"/{name}".endswith(end)]
    if matches and not {".", ".."} & set(given.split("/")):
        return _only_match(f"Image '{image_input}'", matches)
    if not names:
        matches = [n for n in image_names if "/" in n and end.endswith(f"/{n}")]
        if matches:
            return max(matches, key=len)
    raise click.ClickException(get_image_hint_message(recon, image_input))


def _only_match(given: str, matches: list[str]) -> str:
    """The one name in `matches`, or an error that lists them."""
    if len(matches) == 1:
        return matches[0]
    listed = "".join(f"  - {name}\n" for name in matches)
    raise click.ClickException(
        f"{given} is ambiguous - matches multiple images:\n{listed}\n"
        "Please give one of these whole image names instead."
    )


def _workspace_relative_names(path: str, workspace_dir: str) -> list[str]:
    """The names an image at `path`, which is relative to the current directory
    or absolute, would have in the workspace; none when it is outside.

    The path as typed comes first, so that an image that is a link to another
    image is itself, and then the path with its links followed.
    """
    names = []
    for absolute in (os.path.abspath, os.path.realpath):
        try:
            relative = Path(absolute(path)).relative_to(absolute(workspace_dir))
        except ValueError:
            continue
        names.append(relative.as_posix())
    return names


def _image_with_number(file_number: int, image_names: list[str]) -> str:
    """The one image whose file number is `file_number`."""
    numbers = [number_from_filename(name) for name in image_names]
    matches = [n for n, number in zip(image_names, numbers) if number == file_number]
    if matches:
        return _only_match(f"File number {file_number}", matches)

    from .._sfmtool.reconstruction import RangeExpr

    error_msg = f"File number {file_number} not found in reconstruction."
    available_numbers = sorted(number for number in numbers if number is not None)
    if available_numbers:
        range_expr = RangeExpr.from_list(available_numbers)
        error_msg += f"\nAvailable file numbers: {range_expr}"
    raise click.ClickException(error_msg)


def _adjacent_pairs(
    image_names: list[str],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Each image that has a neighbour in its sequence, with that neighbour,
    and the names of the images that have none.

    A sequence is the images of one directory whose file names are the same
    apart from the file number. The neighbour is the next image of the
    sequence, and for the last image the one before it.
    """
    sequences: dict[tuple[str, str], list[str]] = {}
    alone = []
    for name in (image_names[i] for i in image_name_order(image_names)):
        directory, slash, file_name = name.rpartition("/")
        span = file_number_span(file_name)
        if span is None:
            alone.append(name)
            continue
        start, end = span
        key = (directory + slash + file_name[:start], file_name[end:])
        sequences.setdefault(key, []).append(name)

    pairs = []
    for names in sequences.values():
        if len(names) < 2:
            alone.extend(names)
            continue
        pairs.extend(zip(names, names[1:]))
        pairs.append((names[-1], names[-2]))
    return pairs, alone


@click.command("epipolar")
@timed_command
@click.help_option("--help", "-h")
@click.argument("reconstruction_path", type=click.Path(exists=True))
@click.argument("image1", required=False)
@click.argument("image2", required=False)
@click.option(
    "--draw",
    "-d",
    "output_path",
    type=OutputImage(),
    help="Draw epipolar visualization and save to this path. Writes two files: "
    "the given PATH, replacing a file already there, plus a sibling "
    "'<stem>_other<ext>' for the second image, which must not exist yet.",
)
@click.option(
    "--max-features",
    "max_features",
    type=click.IntRange(min=1),
    help="Maximum number of shared features to visualize. Default: all shared features.",
)
@click.option(
    "--line-thickness",
    "line_thickness",
    type=click.IntRange(min=1),
    default=1,
    help="Thickness of epipolar lines in pixels. Default: 1.",
)
@click.option(
    "--feature-size",
    "feature_size",
    type=click.IntRange(min=1),
    default=3,
    help="Size of feature point markers in pixels. Default: 3.",
)
@click.option(
    "--rectify/--no-rectify",
    default=False,
    help="Whether to rectify images, without lens distortion. Not for fisheye "
    "cameras, for two images with the same camera centre, nor for a pair that no "
    "rectified view shows whole, as when one camera is ahead of the other. "
    "Features outside the undistorted pictures are left out.",
)
@click.option(
    "--undistort",
    is_flag=True,
    default=False,
    help="Remove lens distortion before drawing, so that the epipolar lines are "
    "straight. A fisheye image loses its periphery, and features outside the "
    "undistorted pictures are left out. Mutually exclusive with --rectify.",
)
@click.option(
    "--draw-lines/--no-lines",
    "draw_lines",
    default=True,
    help="Whether to draw epipolar lines or horizontal scanlines.",
)
@click.option(
    "--side-by-side/--separate",
    "side_by_side",
    default=False,
    help="Output a single side-by-side image, or two separate images (the second "
    "suffixed `_other` per --draw).",
)
@click.option(
    "--sweep-with-max-features",
    "sweep_max_features",
    type=click.IntRange(min=1),
    help="Run sort-and-sweep matching with this many of "
    "the original SIFT features. Only for a sift_files reconstruction.",
)
@click.option(
    "--sweep-window-size",
    "sweep_window_size",
    type=click.IntRange(min=1),
    default=None,
    help="Window size for sort-and-sweep matching. Default: 30. (Only with --sweep-with-max-features)",
)
@click.option(
    "--pairs-dir",
    "pairs_dir",
    type=click.Path(),
    help="Draw every image with its neighbour in its sequence and save "
    "the pictures to this directory, which must be new or empty. It is marked "
    "with a .sfm-not-photographs file, so that searches for photographs leave it "
    "out.",
)
def epipolar(
    reconstruction_path,
    image1,
    image2,
    output_path,
    max_features,
    line_thickness,
    feature_size,
    rectify,
    undistort,
    draw_lines,
    side_by_side,
    sweep_max_features,
    sweep_window_size,
    pairs_dir,
):
    """Visualize epipolar geometry between two images from a reconstruction.

    RECONSTRUCTION_PATH must be a .sfmr file.

    Two modes are available:

    1. Single pair mode (default): Specify IMAGE1 and IMAGE2 with --draw

    2. Adjacent pairs mode: Use --pairs-dir to process all adjacent pairs

    IMAGE1 and IMAGE2 are each an image name as the reconstruction holds it, a
    file number, a path to the image on disk, a path that ends with an image
    name, or the end of an image name, such as its file name alone. A directory
    that is given must be the image's own. One that several images match is an
    error that lists them.

    The features drawn are the shared tracks', at the reconstruction's keypoints
    when it is an embedded_patches one and at its .sift features otherwise. A
    pair with a photograph that is not its camera's size is refused.

    In adjacent pairs mode, the images of one directory whose file names differ
    only in their number are a sequence, and each image is drawn with the next
    one of its sequence, the last with the one before it. The picture of
    frame_01.jpg is frame_01.png. Images of several directories are drawn in
    subdirectories named as theirs are. A directory that already holds anything
    is refused before anything is written, so no existing file is replaced.

    Example with filenames:

        sfm epipolar reconstruction.sfmr IMG_001.jpg IMG_005.jpg --draw output.png

    Example with file numbers:

        sfm epipolar reconstruction.sfmr 1 5 --draw output.png

    With rectification:

        sfm epipolar reconstruction.sfmr 1 5 --rectify --draw rectified.png

    Adjacent pairs mode:

        sfm epipolar reconstruction.sfmr --pairs-dir output_dir/
    """
    reconstruction_path = check_sfmr_path(reconstruction_path, "Reconstruction path")

    pairs_mode = pairs_dir is not None
    single_mode = image1 is not None or image2 is not None or bool(output_path)

    if pairs_mode and single_mode:
        raise click.UsageError(
            "--pairs-dir is mutually exclusive with IMAGE1, IMAGE2, and --draw."
        )

    if not pairs_mode and not single_mode:
        raise click.UsageError(
            "Must specify either (IMAGE1, IMAGE2, --draw) for single pair mode "
            "or --pairs-dir for adjacent pairs mode."
        )

    if rectify and undistort:
        raise click.UsageError("--rectify and --undistort are mutually exclusive.")

    if sweep_window_size is not None and sweep_max_features is None:
        raise click.UsageError(
            "--sweep-window-size can only be used with --sweep-with-max-features"
        )

    if sweep_max_features is not None and sweep_window_size is None:
        sweep_window_size = 30

    recon = SfmrReconstruction.load(reconstruction_path)
    # The features of a sift_files reconstruction are read from the .sift files
    # of a version 2 workspace. Checked before either mode does any work.
    if sweep_max_features is not None:
        require_sift_files(recon, "--sweep-with-max-features")
    if recon.feature_source == "sift_files":
        try:
            require_version_2_workspace(recon.workspace_dir)
        except Version1WorkspaceError as e:
            raise click.ClickException(str(e)) from None

    if not pairs_mode:
        if image1 is None:
            raise click.UsageError(
                f"Missing argument 'IMAGE1'.\n\n{get_image_hint_message(recon)}"
            )
        if image2 is None:
            raise click.UsageError(
                f"Missing argument 'IMAGE2'.\n\n{get_image_hint_message(recon)}"
            )
        if not output_path:
            raise click.UsageError("Must specify --draw to enable visualization mode.")

    if pairs_mode:
        pairs_dir = Path(pairs_dir)
        try:
            require_new_or_empty_directory(
                pairs_dir,
                command="sfm epipolar --pairs-dir",
                argument="with --pairs-dir",
            )
        except (OSError, ValueError) as e:
            raise click.ClickException(str(e)) from None

        image_names = recon.image_names
        pairs, alone = _adjacent_pairs(image_names)
        if not pairs:
            raise click.ClickException(
                "No adjacent pairs found: no two images of one directory have "
                "file names that differ only in their number."
            )

        try:
            make_picture_directory(pairs_dir)
        except (OSError, ValueError) as e:
            raise click.ClickException(f"Could not create {pairs_dir}: {e}") from None

        click.echo(f"Drawing {len(pairs)} images, each with its neighbour...")
        click.echo(f"Output directory: {pairs_dir}")
        if alone:
            click.echo(
                f"Skipping {len(alone)} image(s) with no neighbour in a "
                f"sequence: {list_images(alone)}"
            )

        pictures = picture_paths(image_names, lambda stem: f"{stem}.png")
        failed = 0
        for i, (image_name, neighbour) in enumerate(pairs):
            click.echo(f"\n[{i + 1}/{len(pairs)}] {image_name} with {neighbour}")
            picture_path = pairs_dir / pictures[image_name]
            try:
                # The directory was empty, so a file here is most likely the
                # picture of an image whose name differs only in letter case.
                if os.path.lexists(picture_path):
                    raise ValueError(f"its picture would replace {picture_path}")
                draw_epipolar_visualization(
                    recon=recon,
                    image1_name=image_name,
                    image2_name=neighbour,
                    output_path=str(picture_path),
                    max_features=max_features,
                    line_thickness=line_thickness,
                    feature_size=feature_size,
                    rectify=rectify,
                    undistort=undistort,
                    draw_lines=draw_lines,
                    side_by_side=side_by_side,
                    save_which="first" if not side_by_side else "both",
                    sweep_max_features=sweep_max_features,
                    sweep_window_size=sweep_window_size,
                )
            except Exception as e:
                click.echo(
                    f"Error drawing {image_name} with {neighbour}: {e}", err=True
                )
                failed += 1

        click.echo(
            f"\nDrew {len(pairs) - failed} of {len(pairs)} images in {pairs_dir}"
        )
        if failed:
            raise click.exceptions.Exit(1)

    else:
        output_path = Path(output_path)

        image1 = resolve_image_name(image1, recon)
        image2 = resolve_image_name(image2, recon)

        try:
            draw_epipolar_visualization(
                recon=recon,
                image1_name=image1,
                image2_name=image2,
                output_path=str(output_path),
                max_features=max_features,
                line_thickness=line_thickness,
                feature_size=feature_size,
                rectify=rectify,
                undistort=undistort,
                draw_lines=draw_lines,
                side_by_side=side_by_side,
                sweep_max_features=sweep_max_features,
                sweep_window_size=sweep_window_size,
            )
        except Exception as e:
            raise click.ClickException(str(e))
