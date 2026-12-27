# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Camera rig file commands (`sfm camrig ...`)."""

import math
from pathlib import Path

import click

from ..camera.cameras import CAMERA_MODEL_NAMES
from .._cli_utils import timed_command
from ._range_options import echo_left_out


@click.group("camrig")
@click.help_option("--help", "-h")
def camrig():
    """Build .camrig camera rig files.

    Use `sfm inspect <FILE.camrig>` to inspect a rig file.
    """


# COLMAP camera-model names accepted by `--camera-model`, shared with `solve`
# and `match` so the three commands cannot drift apart.
_CAMERA_MODELS = CAMERA_MODEL_NAMES


@camrig.command("create")
@timed_command
@click.help_option("--help", "-h")
@click.argument("image_pattern")
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--camera-model",
    type=click.Choice(_CAMERA_MODELS, case_sensitive=False),
    default=None,
    help="COLMAP camera model. Overrides the EXIF-inferred model; "
    "required when --params is used.",
)
@click.option(
    "--resolution",
    default=None,
    help="Image resolution as WIDTHxHEIGHT (e.g. 4000x3000). Every matched "
    "image must have this resolution.",
)
@click.option(
    "--focal-length",
    type=float,
    default=None,
    help="Focal length in pixels; sets both fx and fy.",
)
@click.option(
    "--focal-length-x",
    type=float,
    default=None,
    help="Focal length fx in pixels.",
)
@click.option(
    "--focal-length-y",
    type=float,
    default=None,
    help="Focal length fy in pixels.",
)
@click.option(
    "--principal-point-x",
    type=float,
    default=None,
    help="Principal point cx in pixels.",
)
@click.option(
    "--principal-point-y",
    type=float,
    default=None,
    help="Principal point cy in pixels.",
)
@click.option(
    "--params",
    default=None,
    help="Full camera parameter list in COLMAP order, comma-separated "
    "(e.g. 1400,1400,960,540). Requires --camera-model.",
)
@click.option(
    "--name",
    default=None,
    help="Rig name stored in the file (default: the output file stem).",
)
def create(
    image_pattern,
    output_file,
    camera_model,
    resolution,
    focal_length,
    focal_length_x,
    focal_length_y,
    principal_point_x,
    principal_point_y,
    params,
    name,
):
    """Create a .camrig file for a directory of images.

    Scans the images matched by IMAGE_PATTERN — a .camrig image pattern
    (globs and/or %d-style frame fields) resolved relative to the OUTPUT_FILE
    directory and stored verbatim in the rig, which matches no drawing of
    `sfm sift --draw`, and no image of another workspace below that directory
    unless it names the workspace's directory before its first wildcard — and
    writes a one-camera .camrig. Intrinsics come from pycolmap EXIF inference unless overridden.
    The command fails if the matched images are inconsistent (mixed
    resolutions, mixed inferred models, varying focal lengths) so the caller
    can narrow the pattern and build separate rigs.

    Example usage:

        sfm camrig create 'images/*' my_images.camrig

        sfm camrig create '*.jpg' rig.camrig --camera-model OPENCV \\
            --resolution 4000x3000 \\
            --params 2800,2800,2000,1500,-0.08,0.01,0,0

    """
    from ..camrig.create import build_camrig_from_images

    try:
        summary = build_camrig_from_images(
            Path(output_file),
            image_pattern,
            camera_model=camera_model,
            resolution=resolution,
            focal_length=focal_length,
            focal_length_x=focal_length_x,
            focal_length_y=focal_length_y,
            principal_point_x=principal_point_x,
            principal_point_y=principal_point_y,
            params=params,
            name=name,
        )
    except Exception as e:
        raise click.ClickException(str(e))

    cam = summary["camera"]
    cam_params = cam["parameters"]
    focal = cam_params.get("focal_length_x", cam_params.get("focal_length"))
    click.echo(f"Wrote {summary['output_file']}")
    click.echo(f"  images:   {summary['image_count']}")
    echo_left_out(summary["left_out"], _echo_indented)
    click.echo(f"  pattern:  {summary['pattern']}")
    click.echo(f"  camera:   {cam['model']} {cam['width']}x{cam['height']}")
    if focal is not None:
        click.echo(f"  focal:    {focal:.1f} px")


@camrig.command("cp")
@timed_command
@click.help_option("--help", "-h")
@click.argument("source", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--rig",
    "rig_index",
    type=click.IntRange(min=0),
    default=None,
    help="`.sfmr` or `rig_config.json` source only: index of the rig to copy.",
)
@click.option(
    "--camera",
    "camera_index",
    type=click.IntRange(min=0),
    default=None,
    help="Index into the source's camera pool; copies that one camera as a "
    "single-sensor rig.",
)
@click.option(
    "--sensors",
    "sensors_expr",
    default=None,
    help="`.camrig` source only: sensor indices to keep, as an integer range "
    "expression (e.g. 0-2, 0,2,4).",
)
@click.option(
    "--pattern",
    default=None,
    help="Image pattern for the output sensor. Only valid with --camera.",
)
@click.option(
    "--name",
    default=None,
    help="Rig name stored in the file (default: the source rig name, then the "
    "output file stem).",
)
def cp(source, output_file, rig_index, camera_index, sensors_expr, pattern, name):
    """Build a .camrig by copying from a .sfmr, .camrig or rig_config.json file.

    SOURCE is a `.sfmr` reconstruction, a `.camrig` file or a workspace's
    `rig_config.json`; OUTPUT_FILE is the `.camrig` to write. A selector
    chooses what to copy: `--rig` (a whole rig, `.sfmr` or `rig_config.json`),
    `--camera` (one camera as a single-sensor rig, `.sfmr` or `.camrig`), or
    `--sensors` (a subset of sensors, `.camrig` only). With no selector, a
    `.sfmr` falls back to its lone rig or lone camera, a `rig_config.json` to
    its lone rig, and a `.camrig` is copied whole.

    A rig of a `rig_config.json` becomes a `.camrig` that groups the same
    images into the same sensors and frames: each sensor's image pattern is
    derived from the image files under its `image_prefix`, and the command
    fails, naming the images, when no pattern can do that. Write OUTPUT_FILE
    in the folder of the `rig_config.json` (or under it, in a folder that
    holds all the rig's images); the patterns are relative to the folder of
    OUTPUT_FILE.

    Example usage:

    \b
        # Harvest refined intrinsics from a solved reconstruction
        sfm camrig cp sfmr/solve_001.sfmr photos.camrig --camera 0
        # Copy a solved rig into a reusable .camrig
        sfm camrig cp sfmr/rig_solve.sfmr studio.camrig --rig 0
        # Take three faces out of a six-face cubemap rig
        sfm camrig cp cubemap.camrig front.camrig --sensors 0-2
        # Convert the rig of a workspace's rig_config.json
        sfm camrig cp rig_config.json rig.camrig
    """
    from ..camrig.cp import CamrigCpError, copy_from_camrig, copy_from_sfmr

    src = Path(source)
    out = Path(output_file)

    if camera_index is not None and rig_index is not None:
        raise click.UsageError("--rig and --camera are mutually exclusive.")
    if camera_index is not None and sensors_expr is not None:
        raise click.UsageError("--sensors and --camera are mutually exclusive.")
    if rig_index is not None and sensors_expr is not None:
        raise click.UsageError("--rig and --sensors are mutually exclusive.")
    if pattern is not None and camera_index is None:
        raise click.UsageError(
            "--pattern applies only with --camera (single-sensor output)."
        )

    suffix = src.suffix.lower()
    try:
        if suffix == ".sfmr":
            if sensors_expr is not None:
                raise click.UsageError(
                    "--sensors applies to a .camrig source; use --rig for a "
                    ".sfmr reconstruction."
                )
            summary = copy_from_sfmr(
                src,
                out,
                rig_index=rig_index,
                camera_index=camera_index,
                pattern=pattern,
                name=name,
            )
        elif suffix == ".camrig":
            if rig_index is not None:
                raise click.UsageError(
                    "--rig applies to a .sfmr or rig_config.json source; a .camrig "
                    "holds exactly one rig — use --sensors to pick a subset of "
                    "its sensors."
                )
            summary = copy_from_camrig(
                src,
                out,
                sensors_expr=sensors_expr,
                camera_index=camera_index,
                pattern=pattern,
                name=name,
            )
        elif suffix == ".json":
            if camera_index is not None or sensors_expr is not None:
                raise click.UsageError(
                    "a rig_config.json source takes only --rig; --camera and "
                    "--sensors apply to .sfmr and .camrig sources."
                )
            from ..camrig.from_rig_config import copy_from_rig_config

            summary = copy_from_rig_config(src, out, rig_index=rig_index, name=name)
        else:
            raise click.UsageError(
                f"SOURCE must be a .sfmr, .camrig or rig_config.json file: {src}"
            )
    except CamrigCpError as e:
        raise click.ClickException(str(e))

    if suffix == ".json":
        _echo_rig_config_summary(summary)
        return

    click.echo(f"Wrote {summary['output_file']}")
    click.echo(
        f"  sensors:  {summary['sensor_count']}  "
        f"cameras: {summary['camera_count']}  "
        f"rig type: {summary['rig_type']}"
    )
    if not summary["image_backed"]:
        click.echo(
            "  note:     written geometry-only (no image patterns could be "
            "inferred for every sensor)"
        )
    adjusted = summary.get("adjusted_cameras")
    if adjusted:
        which = ("camera " if len(adjusted) == 1 else "cameras ") + ", ".join(
            str(c) for c in adjusted
        )
        click.echo(
            f"  note:     {which} copied as the shared camera, without the "
            "per-image intrinsic adjustments of its images: a .camrig holds no "
            "per-image data"
        )
    with_scanlines = summary.get("scanlines_cameras")
    if with_scanlines:
        which = ("camera " if len(with_scanlines) == 1 else "cameras ") + ", ".join(
            str(c) for c in with_scanlines
        )
        click.echo(
            f"  note:     {which} copied without the rolling_shutter_scanlines "
            "setting: a .camrig has no place for it"
        )


def _echo_indented(line: str) -> None:
    click.echo(f"  {line}")


def _echo_rig_config_summary(summary: dict) -> None:
    """Print what a `rig_config.json` rig became: each sensor's pattern, image
    count and camera, and the frame count, so the conversion can be checked."""
    click.echo(f"Wrote {summary['output_file']}")
    click.echo(
        f"  rig {summary['rig_index']} (of {summary['rig_count']} in the file): "
        f"{summary['sensor_count']} sensors, {summary['frame_count']} frames, "
        f"{summary['camera_count']} camera(s)"
    )
    for index, sensor in enumerate(summary["sensors"]):
        camera = sensor["camera"]
        click.echo(
            f"  sensor {index}: {sensor['image_prefix']} -> {sensor['pattern']}  "
            f"({sensor['image_count']} images, {camera['model']} "
            f"{camera['width']}x{camera['height']})"
        )
    echo_left_out(summary["left_out"], _echo_indented)
    for index, sensor in enumerate(summary["sensors"]):
        if sensor["camera_inferred_from"] is not None:
            click.echo(
                f"  note:     sensor {index} has no camera_params; its camera was "
                f"inferred from {sensor['camera_inferred_from']} as `sfm solve` "
                "infers it, and the .camrig holds it as a calibration"
            )
    for other in summary["covering_camrigs"]:
        click.echo(
            f"  note:     {other} already covers some of these images; `sfm "
            "solve` refuses an image that two .camrig files cover"
        )


@camrig.command("spherical-tiles")
@timed_command
@click.help_option("--help", "-h")
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--n",
    "n_tiles",
    type=int,
    required=True,
    help="Number of tiles in the rig (>= 2).",
)
@click.option(
    "--equirect-width",
    type=int,
    default=None,
    help="Target equirectangular width in pixels; sets the per-tile pixel "
    "size to 2*pi / width. Mutually exclusive with --arc-per-pixel.",
)
@click.option(
    "--arc-per-pixel",
    type=float,
    default=None,
    help="Angular size of one tile pixel, in radians. Mutually exclusive "
    "with --equirect-width.",
)
@click.option(
    "--overlap-factor",
    type=float,
    default=1.15,
    show_default=True,
    help="Tile FOV safety margin over the worst-case gap between tiles.",
)
@click.option(
    "--centre",
    nargs=3,
    type=float,
    default=(0.0, 0.0, 0.0),
    show_default=True,
    help="Rig optical centre in world space (three floats: x y z).",
)
@click.option(
    "--atlas-cols",
    type=int,
    default=None,
    help="Atlas column count (default: ceil(sqrt(n))).",
)
@click.option(
    "--seed",
    type=int,
    default=None,
    help="Relaxer seed for reproducible tile placement.",
)
@click.option(
    "--name",
    default=None,
    help="Rig name stored in the file (default: the output file stem).",
)
def spherical_tiles(
    output_file,
    n_tiles,
    equirect_width,
    arc_per_pixel,
    overlap_factor,
    centre,
    atlas_cols,
    seed,
    name,
):
    """Build a spherical tile rig and write it to a .camrig file.

    Discretises the sphere into N co-centric pinhole tiles and stores the
    rig as OUTPUT_FILE. The tile look directions come from a relaxed
    sphere-point set; pass --seed for a reproducible layout.

    Example usage:

        sfm camrig spherical-tiles tiles.camrig --n 1280 --equirect-width 1024

        sfm camrig spherical-tiles tiles.camrig --n 320 --arc-per-pixel 0.012 \\
            --overlap-factor 1.2 --seed 42

    """
    if (equirect_width is None) == (arc_per_pixel is None):
        raise click.UsageError(
            "Pass exactly one of --equirect-width or --arc-per-pixel."
        )
    if equirect_width is not None:
        if equirect_width < 1:
            raise click.UsageError("--equirect-width must be >= 1.")
        arc_per_pixel = 2.0 * math.pi / equirect_width

    from .._sfmtool.spherical import SphericalTileRig

    output_file = Path(output_file)
    try:
        rig = SphericalTileRig(
            n=n_tiles,
            arc_per_pixel=arc_per_pixel,
            centre=list(centre),
            overlap_factor=overlap_factor,
            atlas_cols=atlas_cols,
            seed=seed,
        )
        rig.write_camrig(str(output_file), name=name)
    except Exception as e:
        raise click.ClickException(str(e))

    atlas_w, atlas_h = rig.atlas_size
    click.echo(f"Wrote {output_file}")
    click.echo(f"  tiles:      {len(rig)}")
    click.echo(f"  patch size: {rig.patch_size} px")
    click.echo(f"  atlas:      {atlas_w}x{atlas_h} px ({rig.atlas_cols} cols)")
    click.echo(f"  tile FOV:   {math.degrees(2.0 * rig.half_fov_rad):.2f} deg")
