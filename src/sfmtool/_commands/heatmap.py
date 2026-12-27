# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Heatmap visualization command for reconstruction quality metrics."""

import re
from pathlib import Path, PurePosixPath

import click
import numpy as np

from .._cli_utils import timed_command
from .._filenames import flat_picture_paths
from .._output_directory import WrittenFiles, make_picture_directory
from ._sfmr_path import check_sfmr_path
from .._sfmtool.reconstruction import SfmrReconstruction
from .._workspace import require_version_2_workspace
from ..sift.file import checked_sift_path
from ..fileio import SiftFile
from ..visualization import render_heatmap_overlay
from ._output_path import PictureDirectory


def _observations_by_image(
    track_image_indexes: np.ndarray,
    track_feature_indexes: np.ndarray,
    track_point_indexes: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each observing image's ``(feature_indexes, point_indexes)``, as int32.

    The keys are the image indexes that have at least one observation, in
    ascending order, and each image's observations keep their order in the
    track arrays.
    """
    order = np.argsort(track_image_indexes, kind="stable")
    images, starts = np.unique(track_image_indexes[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    features = np.asarray(track_feature_indexes)[order].astype(np.int32)
    points = np.asarray(track_point_indexes)[order].astype(np.int32)
    return {
        int(image): (features[start:end], points[start:end])
        for image, start, end in zip(images, starts, ends)
    }


def _insert_metric_before_number(stem: str, metric: str) -> str:
    """Insert metric name before trailing number in filename stem.

    Examples:
        seoul_bull_sculpture_07, reproj -> seoul_bull_sculpture_reproj_07
        image_001, angle -> image_angle_001
        frame12, tracks -> frame_tracks_12
        noNumber, reproj -> noNumber_reproj
    """
    # Match trailing digits (with optional underscore/dash separator)
    match = re.search(r"([_-]?)(\d+)$", stem)
    if match:
        separator, number = match.groups()
        prefix = stem[: match.start()]
        # Use underscore as separator if prefix doesn't end with one
        if prefix and not prefix.endswith(("_", "-")):
            prefix += "_"
        return f"{prefix}{metric}{separator}{number}"
    else:
        # No trailing number, just append
        return f"{stem}_{metric}"


def _max_ray_angles_deg(recon) -> np.ndarray:
    """Each point's ``max_ray_angle_deg`` in degrees, indexed by point.

    This is the track table's ``max_ray_angle_deg`` column: the widest angle
    between two of the point's viewing rays, ``0`` for a point at infinity
    (every sighting of a direction casts the same ray) and for a track with
    fewer than two rays.
    """
    from .._sfmtool.analysis import track_table

    table = track_table(recon, ["max_ray_angle_deg"])
    angles = np.full(recon.point_count, np.nan, dtype=np.float64)
    angles[table["point_index"]] = table["max_ray_angle_deg"]
    return angles


def _heatmap_paths(image_names: list[str], metric: str) -> dict[str, PurePosixPath]:
    """Where the heatmap of `metric` goes for each image, relative to the output
    directory."""
    return flat_picture_paths(
        image_names, lambda stem: f"{_insert_metric_before_number(stem, metric)}.png"
    )


@click.command("heatmap")
@timed_command
@click.help_option("--help", "-h")
@click.argument("reconstruction_path", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=PictureDirectory(),
    required=True,
    help="Output directory for heatmap images: a new or empty one, which is marked "
    "with a .sfm-not-photographs file so that searches for photographs leave it "
    "out, or one that is marked already.",
)
@click.option(
    "--metric",
    "metric",
    type=click.Choice(["reproj", "tracks", "angle", "all"]),
    default="all",
    help="Metric to visualize: reproj (reprojection error), tracks (track length), "
    "angle (triangulation angle), or all (default).",
)
@click.option(
    "--colormap",
    "colormap",
    type=click.Choice(["viridis", "plasma", "jet", "coolwarm", "error", "tracks"]),
    default=None,
    help="Colormap to use. Default depends on metric.",
)
@click.option(
    "--radius",
    "radius",
    type=int,
    default=5,
    help="Radius of feature circles in pixels (default: 5).",
)
@click.option(
    "--alpha",
    "alpha",
    type=float,
    default=0.7,
    help="Opacity of overlay (0.0-1.0, default: 0.7).",
)
def heatmap(
    reconstruction_path,
    output_dir,
    metric,
    colormap,
    radius,
    alpha,
):
    """Visualize reconstruction quality metrics as heatmaps on images.

    Renders colored overlays showing per-feature quality metrics:

    \b
    - reproj: Reprojection error (pixels) - how well 3D points project back
    - tracks: Track length - number of images observing each point
    - angle: Triangulation angle (degrees) - baseline quality

    Each metric uses an appropriate colormap by default:
    - reproj: error (green=good, red=bad)
    - tracks: tracks (blue=few, red=many)
    - angle: viridis (purple=small, yellow=large)

    Output images are saved with the metric inserted before any trailing number
    (e.g., image_001 with metric reproj -> image_reproj_001.png), and with __ for
    each / of the image's name. When two images would share a file name that way,
    all are saved in subdirectories instead, as the images are.

    Examples:

        # Generate all heatmaps for a reconstruction
        sfm heatmap result.sfmr -o heatmaps/

        # Generate only reprojection error heatmaps
        sfm heatmap result.sfmr -o heatmaps/ --metric reproj

        # Use custom colormap and larger markers
        sfm heatmap result.sfmr -o heatmaps/ --colormap jet --radius 8
    """
    reconstruction_path = Path(reconstruction_path)
    output_dir = Path(output_dir)

    # Validate .sfmr extension
    reconstruction_path = check_sfmr_path(reconstruction_path, "Reconstruction path")

    # Determine which metrics to generate
    if metric == "all":
        metrics = ["reproj", "tracks", "angle"]
    else:
        metrics = [metric]

    # Default colormaps for each metric
    default_colormaps = {
        "reproj": "error",
        "tracks": "tracks",
        "angle": "viridis",
    }

    try:
        # Load reconstruction
        click.echo(f"Loading reconstruction: {reconstruction_path}")
        recon = SfmrReconstruction.load(reconstruction_path)

        click.echo(f"  Images: {recon.image_count}")
        click.echo(f"  3D points: {recon.point_count}")
        click.echo(f"  Observations: {recon.observation_count}")
        # The feature positions are read from the .sift files of a version 2
        # workspace; checked before any work.
        if recon.feature_source == "sift_files":
            require_version_2_workspace(recon.workspace_dir)

        # Pre-compute triangulation angles if needed
        if "angle" in metrics:
            click.echo("Computing triangulation angles...")
            tri_angles = _max_ray_angles_deg(recon)
        else:
            tri_angles = None

        # Group the observations by image.
        click.echo("Building feature-to-point mapping...")

        # The feature positions come from each image's .sift file, which a
        # reconstruction whose features are embedded patches does not index.
        track_feature_indexes = recon.track_feature_indexes
        if track_feature_indexes is None:
            raise ValueError(
                "heatmap reads feature positions from .sift files, and this "
                "reconstruction has no feature indexes (its features are "
                "embedded patches)"
            )
        # Read each getter once, outside the loop.
        image_features = _observations_by_image(
            recon.track_image_indexes,
            track_feature_indexes,
            recon.track_point_indexes,
        )
        image_names = recon.image_names
        # The files those feature indexes refer to, checked before any drawing.
        content_hashes = recon.sift_content_hashes
        sift_paths = {
            i: checked_sift_path(recon, image_names[i], content_hashes[i])
            for i in image_features
        }
        rms_reprojection_errors = recon.rms_reprojection_errors
        observation_counts = recon.observation_counts

        # Process each image.
        make_picture_directory(output_dir)
        output_paths = {m: _heatmap_paths(image_names, m) for m in metrics}
        written = WrittenFiles()
        total_images = len(image_features)
        processed = 0

        for img_idx, (feat_indices, point_indices) in image_features.items():
            image_name = image_names[img_idx]
            image_path = Path(recon.workspace_dir) / image_name

            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

            # Get feature positions from SIFT file
            with SiftFile(sift_paths[img_idx]) as reader:
                all_positions = reader.read_positions()

            # Get positions of tracked features only
            tracked_positions = all_positions[feat_indices]

            # Generate heatmap for each metric
            for m in metrics:
                # Get metric values for tracked points
                if m == "reproj":
                    values = rms_reprojection_errors[point_indices]
                    metric_label = "Reproj Error (px)"
                elif m == "tracks":
                    values = observation_counts[point_indices].astype(np.float64)
                    metric_label = "Track Length"
                elif m == "angle":
                    values = tri_angles[point_indices]
                    metric_label = "Tri Angle (deg)"
                else:
                    continue

                # Determine colormap
                cmap = colormap if colormap else default_colormaps[m]

                output_path = output_dir / output_paths[m][image_name]
                written.require_not_written(
                    output_path, what=f"The heatmap of {image_name}"
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Render heatmap
                render_heatmap_overlay(
                    image_path,
                    tracked_positions,
                    values,
                    output_path,
                    metric_name=metric_label,
                    colormap=cmap,
                    radius=radius,
                    alpha=alpha,
                )
                written.add(output_path)

            processed += 1
            if processed % 10 == 0 or processed == total_images:
                click.echo(f"  Processed {processed}/{total_images} images")

        click.echo(f"\nHeatmaps saved to: {output_dir}")

    except Exception as e:
        raise click.ClickException(str(e))
