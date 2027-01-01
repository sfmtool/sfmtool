# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Summary printers for `sfm inspect`.

One ``print_*_summary`` function per inspectable file type. Each prints a
compact label/value block by default and a fuller report with ``verbose=True``.
"""

import textwrap
from pathlib import Path

import click
import numpy as np

from .._sfmtool.reconstruction import SfmrReconstruction
from .._sfmtool.spatial import KdTree3d
from .._histogram_utils import (
    create_histogram,
    print_histogram,
    render_histogram_string,
)
from .._progress import _poll_counts
from .point_or_bearing import echo_count, print_point_or_bearing_brief

# The inverse-depth z under which the report counts a point as near infinity:
# its depth is within a quarter of its own uncertainty. A reading of the
# diagnostic only; what is stored as a point or a bearing is decided by the
# point-or-bearing test.
DEPTH_RELIABILITY_Z_CUTOFF = 4.0


class InspectError(Exception):
    """Raised when a file fails its integrity check during inspection."""


def _print_block(rows: list[tuple[str, str]]) -> None:
    """Print aligned ``label: value`` rows."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        click.echo(f"{(label + ':'):<{width + 1}} {value}")


def _human_size(num_bytes: int) -> str:
    """Format a byte count as a human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def _check_integrity(valid: bool, errors: list[str]) -> None:
    """Print integrity errors and raise if a file failed verification."""
    if valid:
        return
    for err in errors:
        click.echo(f"  {err}")
    raise InspectError("integrity verification failed")


# ---------------------------------------------------------------------------
# Image readings
# ---------------------------------------------------------------------------

# How many of a reconstruction's least sharp images the verbose report names.
LEAST_SHARP_IMAGE_COUNT = 5


def _image_to_gray_text(image_to_gray: dict) -> str:
    """An ``image_to_gray`` object as one line: its formula, and its rounding."""
    text = image_to_gray["formula"]
    bits = image_to_gray.get("quantize_bits")
    if bits is not None:
        text += f", rounded to {bits} bits"
    return text


def _image_reading_rows(readings, indent: str = "") -> list[tuple[str, str]]:
    """The rows of one image's ``ImageReadings``: the two stored readings,
    then the axis ratio and the coherence it derives from the tensor."""
    exx, eyy, exy = readings.gradient_structure_tensor_xx_yy_xy
    axis_ratio = readings.axis_ratio
    return [
        (f"{indent}Sharpness", f"{readings.sharpness:.4g}"),
        (
            f"{indent}Gradient structure tensor",
            f"Exx {exx:.4g}, Eyy {eyy:.4g}, Exy {exy:.4g}",
        ),
        (
            f"{indent}Axis ratio",
            "n/a (flat image)" if axis_ratio is None else f"{axis_ratio:.3f}",
        ),
        (f"{indent}Coherence", f"{readings.coherence:.3f}"),
    ]


def _sharpness_spread_text(sharpness: np.ndarray) -> str:
    """``min A, median B, max C`` of a reconstruction's sharpness values."""
    return (
        f"min {float(sharpness.min()):.4g}, "
        f"median {float(np.median(sharpness)):.4g}, "
        f"max {float(sharpness.max()):.4g}"
    )


def _print_sfmr_image_readings(recon: SfmrReconstruction) -> None:
    """The verbose report's image readings: the conversion, the sharpness
    spread and histogram, and the least sharp images by name."""
    sharpness = recon.sharpness
    if sharpness is None:
        click.echo("\nImage readings: none")
        return
    click.echo("\nImage readings:")
    click.echo(f"  Conversion: {_image_to_gray_text(recon.image_to_gray)}")
    click.echo(f"  Sharpness: {_sharpness_spread_text(sharpness)}")
    num_buckets = 32
    counts, edges = create_histogram(sharpness.astype(np.float64), num_buckets)
    click.echo("    Sharpness distribution:")
    click.echo(f"      {render_histogram_string(counts)}")
    click.echo(f"      {edges[0]:<12.4g}{'':>{num_buckets - 24}}{edges[-1]:>12.4g}")
    image_names = recon.image_names
    count = min(LEAST_SHARP_IMAGE_COUNT, len(image_names))
    click.echo(f"  Least sharp {count} images:")
    for i in np.argsort(sharpness, kind="stable")[:count]:
        click.echo(f"    {sharpness[i]:.4g}  {image_names[i]}")


# ---------------------------------------------------------------------------
# .sfmr reconstructions
# ---------------------------------------------------------------------------


def _sfmr_heavy_columns(path: Path) -> tuple[bool, int | None]:
    """Whether a `.sfmr` carries thumbnails, and its patch bitmap edge.

    Read off the archive's entry names, which pin both (the thumbnail entry is
    present or absent, and the bitmap entry is named for its `R`), so nothing is
    decompressed.
    """
    import zipfile

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    has_thumbnails = any(n.startswith("images/thumbnails_y_x_rgb.") for n in names)
    resolution = None
    for name in names:
        if name.startswith("points3d/patch_bitmaps_y_x_rgba."):
            # points3d/patch_bitmaps_y_x_rgba.{P}.{R}.{R}.4.uint8.zst
            resolution = int(name.split(".")[2])
    return has_thumbnails, resolution


def _heavy_column_rows(
    has_thumbnails: bool, bitmap_resolution: int | None
) -> list[tuple[str, str]]:
    """The two rows that say whether a viewer will need the photographs."""
    bitmaps = (
        f"{bitmap_resolution}x{bitmap_resolution}"
        if bitmap_resolution is not None
        else "no"
    )
    return [
        ("Thumbnails", "yes" if has_thumbnails else "no"),
        ("Patch bitmaps", bitmaps),
    ]


def _sfmr_patch_surface_resolution(path: Path) -> int | None:
    """The `R` of a `.sfmr`'s patch surfaces, or `None` where it holds none.

    Read off the height field's entry name,
    `points3d/patch_height_codes_y_x.{P}.{R}.{R}.int8.zst`, so nothing is
    decompressed.
    """
    import zipfile

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    for name in names:
        if name.startswith("points3d/patch_height_codes_y_x."):
            return int(name.split(".")[2])
    return None


def _patch_surface_row(resolution: int | None) -> tuple[str, str]:
    """The row that says whether a reconstruction holds patch surfaces, the
    mode `--to-patch-surfaces` converts it into, and at which resolution."""
    return (
        "Patch surfaces",
        f"{resolution}x{resolution}" if resolution is not None else "no",
    )


def _patch_parent_rows(parents: np.ndarray | None) -> list[tuple[str, str]]:
    """The row that says how many patches have a parent, from the
    `patch_parent_point_indexes` column; no row where none has."""
    if parents is None:
        return []
    count = int(np.count_nonzero(parents != np.iinfo(np.uint32).max))
    return [("Patches with a parent", f"{count:,}")] if count else []


def _absolute_path_text(workspace_info: dict) -> str:
    """A recorded absolute workspace path, or what an empty one means."""
    absolute = workspace_info.get("absolute_path", "unknown")
    return absolute if absolute else "(none recorded)"


def _sfmr_readings_text(data: dict) -> str:
    """The default summary's image readings row, from the dict `read_sfmr`
    returns: the sharpness spread and the conversion."""
    return (
        f"sharpness {_sharpness_spread_text(np.asarray(data['sharpness']))}  "
        f"({_image_to_gray_text(data['image_to_gray'])})"
    )


def _edges_text(annotations: dict | None) -> str | None:
    """What both reports say of the stored edges, from the annotations dict
    (`read_sfmr`'s key and `SfmrReconstruction.annotations`): the edges,
    their vertices and the number of images the vertices are in. `None` when
    no edge is stored."""
    from .._stored_edges import edges_text

    edge = (annotations or {}).get("edge")
    if edge is None:
        return None
    image_indexes = edge["image_indexes"]
    return edges_text(
        len(edge["vertex_counts"]), len(image_indexes), len(np.unique(image_indexes))
    )


def print_sfmr_summary(path: Path, verbose: bool = False) -> None:
    """Inspect a `.sfmr` reconstruction file."""
    from .._sfmtool.fileio import read_sfmr, read_sfmr_metadata, verify_sfmr

    valid, errors = verify_sfmr(str(path))

    if verbose:
        recon = SfmrReconstruction.load(path)
        print_reconstruction_summary(recon, recon_name=path.name)
        click.echo(f"Integrity: {'OK' if valid else 'FAILED'}")
        _check_integrity(valid, errors)
        return

    meta = read_sfmr_metadata(str(path))
    point_count = meta["point_count"]
    infinity = meta.get("infinity_point_count", 0)
    points_value = f"{point_count:,}"
    if infinity:
        points_value += f"  ({infinity:,} at infinity)"

    rows = [
        ("File", path.name),
        ("Format", f".sfmr version {meta['version']}"),
        ("Operation", f"{meta['operation']}  ({meta['tool']} {meta['tool_version']})"),
        ("Images", f"{meta['image_count']:,}"),
        ("Cameras", f"{meta['camera_count']:,}"),
        ("3D points", points_value),
        ("Observations", f"{meta['observation_count']:,}"),
    ]
    rows.extend(_heavy_column_rows(*_sfmr_heavy_columns(path)))
    rows.append(_patch_surface_row(_sfmr_patch_surface_resolution(path)))
    data = read_sfmr(str(path))
    rows.extend(_patch_parent_rows(data["patch_parent_point_indexes"]))
    rows.append(("Image readings", _sfmr_readings_text(data)))
    if meta.get("rig_count"):
        rows.append(
            (
                "Rigs",
                f"{meta['rig_count']} rigs, {meta.get('sensor_count', 0)} sensors, "
                f"{meta.get('frame_count', 0)} frames",
            )
        )
    edges = _edges_text(data["annotations"])
    if edges is not None:
        rows.append(("Edges", edges))
    rows.append(("Integrity", "OK" if valid else "FAILED"))
    _print_block(rows)
    _check_integrity(valid, errors)


# ---------------------------------------------------------------------------
# .sift feature files
# ---------------------------------------------------------------------------


def _sift_conversion_rows(feature_options) -> list[tuple[str, str]]:
    """The verbose ``Image to gray`` row of a ``.sift`` file."""
    return [("Image to gray", _image_to_gray_text(feature_options["image_to_gray"]))]


def print_sift_summary(path: Path, verbose: bool = False) -> None:
    """Inspect a `.sift` feature file."""
    from .._sfmtool.fileio import read_sift_metadata, verify_sift
    from ..sift import ImageReadings
    from ..sift.file import feature_size_x, feature_size_y
    from ..fileio import SiftFile

    valid, errors = verify_sift(str(path))
    info = read_sift_metadata(str(path))
    meta = info["metadata"]
    tool_meta = info["feature_tool_metadata"]
    hashes = info["content_hash"]

    rows = [
        ("File", path.name),
        ("Format", f".sift version {meta['version']}"),
        (
            "Image",
            f"{meta['image_name']}  ({meta['image_width']}x{meta['image_height']})",
        ),
        ("Features", f"{meta['feature_count']:,}"),
        ("Feature tool", tool_meta["feature_tool"]),
    ]
    rows += _image_reading_rows(
        ImageReadings(meta["sharpness"], meta["gradient_structure_tensor_xx_yy_xy"])
    )
    rows.append(("Integrity", "OK" if valid else "FAILED"))
    _print_block(rows)

    if verbose:
        click.echo("")
        _print_block(
            [
                ("Image file size", _human_size(meta["image_file_size"])),
                ("Image file hash", meta["image_file_xxh128"]),
                ("Feature tool hash", hashes["feature_tool_xxh128"]),
                ("Content hash", hashes["content_xxh128"]),
                ("Feature options", str(tool_meta["feature_options"])),
            ]
            + _sift_conversion_rows(tool_meta["feature_options"])
        )
        click.echo("\nTop 5 features (by size):")
        with SiftFile(path) as reader:
            positions = reader.read_positions(count=5)
            affine_shapes = reader.read_affine_shapes(count=5)
        sizes_x = feature_size_x(affine_shapes)
        sizes_y = feature_size_y(affine_shapes)
        for i, (pos, sx, sy) in enumerate(zip(positions, sizes_x, sizes_y), 1):
            click.echo(
                f"  {i}. pos=({pos[0]:.2f}, {pos[1]:.2f}), size=({sx:.2f}, {sy:.2f})"
            )

    _check_integrity(valid, errors)


# ---------------------------------------------------------------------------
# .matches files
# ---------------------------------------------------------------------------


def print_matches_summary(path: Path, verbose: bool = False) -> None:
    """Inspect a `.matches` file."""
    from .._sfmtool.fileio import read_matches_metadata, verify_matches

    valid, errors = verify_matches(str(path))
    meta = read_matches_metadata(str(path))

    has_clusters = meta.get("has_clusters", False)
    tool_label = f"{meta['matching_tool']} {meta['matching_tool_version']}".strip()
    rows = [
        ("File", path.name),
        ("Format", f".matches version {meta['version']}"),
        ("Matching", f"{meta['matching_method']}  ({tool_label})"),
        ("Images", f"{meta['image_count']:,}"),
    ]
    if has_clusters:
        rows += [
            ("Backbone", "clusters"),
            ("Clusters", f"{meta['cluster_count']:,}"),
            ("Cluster members", f"{meta['cluster_member_count']:,}"),
            (
                "Cluster patches",
                "yes" if meta.get("has_cluster_patches", False) else "no",
            ),
        ]
    else:
        rows += [
            ("Image pairs", f"{meta['image_pair_count']:,}"),
            ("Matches", f"{meta['match_count']:,}"),
        ]
    rows += [
        ("Two-view geom", "yes" if meta["has_two_view_geometries"] else "no"),
        ("Integrity", "OK" if valid else "FAILED"),
    ]
    _print_block(rows)

    if verbose:
        from .._sfmtool.fileio import read_matches

        click.echo("")
        ws = meta.get("workspace", {})
        _print_block(
            [
                ("Timestamp", meta.get("timestamp", "unknown")),
                ("Workspace", ws.get("absolute_path", "unknown")),
                ("Matching options", str(meta.get("matching_options", {}))),
            ]
        )

        data = read_matches(str(path))

        if has_clusters:
            cluster_sizes = np.diff(np.asarray(data["cluster_starts"], dtype=np.int64))
            if cluster_sizes.size > 0:
                click.echo(
                    f"\nCluster sizes: {cluster_sizes.size:,} clusters, "
                    f"{int(cluster_sizes.sum()):,} members, "
                    f"min {int(cluster_sizes.min())}, "
                    f"max {int(cluster_sizes.max())}, "
                    f"mean {cluster_sizes.mean():.1f}"
                )
                print_histogram(
                    cluster_sizes.astype(np.float64),
                    "Cluster size (members)",
                    show_stats=False,
                )

        # Pairwise view: stored pairs, or the canonical cluster expansion
        # (descriptor distances are NaN for the latter — no .sift lookup here).
        from ..feature_match import pairs_from_matches

        with _poll_counts(echo_count) as progress:
            pairs_view = pairs_from_matches(data, progress=progress)
        pair_label = (
            "Matches per pair (derived)" if has_clusters else "Matches per pair"
        )
        match_counts = np.asarray(pairs_view["match_counts"])
        if match_counts.size > 0:
            click.echo(
                f"\n{pair_label}: {match_counts.size:,} pairs, "
                f"min {int(match_counts.min())}, "
                f"max {int(match_counts.max())}, mean {match_counts.mean():.1f}"
            )
            print_histogram(
                match_counts.astype(np.float64),
                pair_label,
                show_stats=False,
            )

        distances = np.asarray(pairs_view["match_descriptor_distances"])
        distances = distances[np.isfinite(distances)]
        if distances.size > 0:
            click.echo(
                f"\nDescriptor distances: min {distances.min():.1f}, "
                f"max {distances.max():.1f}, mean {distances.mean():.1f}"
            )
            print_histogram(
                distances.astype(np.float64),
                "Descriptor distance",
                show_stats=False,
            )

        if meta["has_two_view_geometries"]:
            tvg = data["tvg_metadata"]
            click.echo(
                f"\nTwo-view geometries: {tvg['inlier_count']:,} total inliers "
                f"({tvg.get('verification_tool', 'unknown')})"
            )
            inlier_counts = np.asarray(data["inlier_counts"])
            if inlier_counts.size > 0:
                print_histogram(
                    inlier_counts.astype(np.float64),
                    "Inliers per pair",
                    show_stats=False,
                )

    _check_integrity(valid, errors)


# ---------------------------------------------------------------------------
# .camrig camera rigs
# ---------------------------------------------------------------------------


def print_camrig_summary(path: Path, verbose: bool = False) -> None:
    """Inspect a `.camrig` camera rig file."""
    from .._sfmtool.fileio import read_camrig_metadata, verify_camrig

    valid, errors = verify_camrig(str(path))
    info = read_camrig_metadata(str(path))
    meta = info["metadata"]

    rows = [
        ("File", path.name),
        ("Format", f".camrig version {meta['version']}"),
        ("Name", meta["name"]),
        ("Rig type", meta["rig_type"]),
        ("Sensors", f"{meta['sensor_count']:,}"),
        ("Cameras", f"{meta['camera_count']:,}"),
        ("Integrity", "OK" if valid else "FAILED"),
    ]
    _print_block(rows)

    if verbose:
        from .._sfmtool.fileio import read_camrig

        attrs = meta.get("rig_attributes")
        if isinstance(attrs, dict) and attrs:
            click.echo("\nRig attributes:")
            _print_block([(f"  {k}", str(v)) for k, v in attrs.items()])

        click.echo(f"\nContent hash: {info['content_hash']['content_xxh128']}")

        data = read_camrig(str(path))
        click.echo("\nCameras:")
        for idx, cam in enumerate(data["cameras"]):
            click.echo(f"  Camera {idx}: {cam['model']} {cam['width']}x{cam['height']}")

    _check_integrity(valid, errors)


# ---------------------------------------------------------------------------
# Image files
# ---------------------------------------------------------------------------

_IMAGE_FORMAT_NAMES = {
    ".png": "PNG image",
    ".jpg": "JPEG image",
    ".jpeg": "JPEG image",
    ".tif": "TIFF image",
    ".tiff": "TIFF image",
    ".bmp": "BMP image",
}


def _image_conversion_for(path: Path):
    """The grey conversion an image's readings are taken through, and where it
    came from: the workspace's recorded conversion when the image is inside
    one, else the ``sfmtool`` feature tool's default."""
    from .._workspace import load_workspace_config
    from ..workspace import (
        find_workspace_for_path,
        recorded_image_to_gray,
        tool_image_to_gray,
    )

    workspace_dir = find_workspace_for_path(path.resolve())
    if workspace_dir is None:
        return tool_image_to_gray("sfmtool"), "default conversion, no workspace"
    config = load_workspace_config(workspace_dir)
    conversion = recorded_image_to_gray(
        config["feature_tool"], config.get("feature_options", {})
    )
    return conversion, "the workspace's conversion"


def _image_readings_of(path: Path, image_to_gray):
    """The readings of the image file at ``path`` through ``image_to_gray``."""
    from ..fileio import read_image_rgb
    from ..sift import image_readings_from_rgb

    return image_readings_from_rgb(read_image_rgb(path), image_to_gray)


def print_image_summary(path: Path, verbose: bool = False) -> None:
    """Inspect an image file."""
    from ..camera.setup import _read_image_size

    width, height = _read_image_size(path)
    rows = [
        ("File", path.name),
        ("Format", _IMAGE_FORMAT_NAMES.get(path.suffix.lower(), "image")),
        ("Dimensions", f"{width}x{height}"),
        ("File size", _human_size(path.stat().st_size)),
    ]
    _print_block(rows)

    if verbose:
        from ..camera.setup import _infer_camera

        click.echo("")
        try:
            cam = _infer_camera(path)
            click.echo("Inferred camera (EXIF):")
            _print_block(
                [
                    ("  Model", cam.model.name),
                    ("  Dimensions", f"{cam.width}x{cam.height}"),
                    ("  Focal length", f"{cam.params[0]:.1f} px"),
                ]
            )
        except Exception as e:
            click.echo(f"Inferred camera (EXIF): unavailable ({e})")

        click.echo("")
        try:
            image_to_gray, source = _image_conversion_for(path)
            readings = _image_readings_of(path, image_to_gray)
        except Exception as e:
            click.echo(f"Image readings: unavailable ({e})")
        else:
            click.echo(f"Image readings ({source}):")
            _print_block(
                [("  Conversion", _image_to_gray_text(image_to_gray.to_dict()))]
                + _image_reading_rows(readings, indent="  ")
            )


# ---------------------------------------------------------------------------
# .sfmr verbose report
# ---------------------------------------------------------------------------


def _print_tool_options(tool_options) -> None:
    """Print the operation's recorded tool parameters under the Metadata block.

    ``tool_options`` is the free-form dict the producing command stored — the
    ordered ``transforms`` list for ``xform``, solver flags for ``solve``, and
    so on. The ``transforms`` list is printed first (one entry per line);
    remaining keys follow in sorted order. Nothing is printed when it is absent
    or empty.
    """
    if not tool_options:
        return
    click.echo("  Tool options:")
    transforms = tool_options.get("transforms")
    if isinstance(transforms, list):
        click.echo("    transforms:")
        for transform in transforms:
            click.echo(f"      - {transform}")
    for key in sorted(k for k in tool_options if k != "transforms"):
        click.echo(f"    {key}: {tool_options[key]}")


def _correction_size_lines(recon: SfmrReconstruction) -> dict[int, list[str]]:
    """Per camera whose images vary a radial correction or rolling-shutter
    rates, the lines giving their sizes in pixels over its images.

    ``Radial correction at the spline domain end: median 0.84 px, max 2.10 px
    over 17 images``, from the absolute value of each image's ``f_i·e_i1``,
    and ``Rolling-shutter displacement at the bottom edge centre: median 0.52
    px, max 1.30 px over 17 images`` (the edge named by the camera's scanlines
    setting and principal point), as
    :func:`sfmtool.analyze._correction_sizes.image_correction_sizes` measures
    them. A camera varies a correction when ``recon.varied_image_adjustments``
    names it: when its flags list it or one of its images holds a non-zero
    value of it.
    """
    from ._correction_sizes import image_correction_sizes, rolling_shutter_edge

    if not any(
        p in ("radial_bspline", "rolling_shutter")
        for c in range(recon.camera_count)
        for p in recon.varied_image_adjustments(c)
    ):
        return {}
    sizes = image_correction_sizes(recon)
    camera_indexes = np.asarray(recon.camera_indexes)
    scanlines = recon.rolling_shutter_scanlines
    lines: dict[int, list[str]] = {}
    for c, camera in enumerate(recon.cameras):
        mask = camera_indexes == c
        for key in ("radial_bspline", "rolling_shutter"):
            values = np.abs(sizes[key][mask])
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            if key == "radial_bspline":
                what = "Radial correction at the spline domain end"
            else:
                edge, _, _ = rolling_shutter_edge(camera, scanlines[c])
                what = f"Rolling-shutter displacement at the {edge}"
            lines.setdefault(c, []).append(
                f"{what}: median {np.median(values):.2f} px, max "
                f"{values.max():.2f} px over {values.size} images"
            )
    return lines


def print_reconstruction_summary(
    recon: SfmrReconstruction, recon_name: str | None = None
):
    """Print a detailed summary of a reconstruction file."""
    metadata = recon.source_metadata

    if recon_name is None:
        recon_name = metadata.get("source_path", "reconstruction")
        if "/" in recon_name or "\\" in recon_name:
            recon_name = Path(recon_name).name

    click.echo(f"\nReconstruction file: {recon_name}")
    click.echo("=" * 70)

    # Metadata
    click.echo("\nMetadata:")
    click.echo(f"  Operation: {metadata.get('operation', 'unknown')}")
    click.echo(f"  Tool: {metadata.get('tool', 'unknown')}")
    click.echo(f"  Tool version: {metadata.get('tool_version', 'unknown')}")
    click.echo(f"  Timestamp: {metadata.get('timestamp', 'unknown')}")
    _print_tool_options(metadata.get("tool_options"))

    # Workspace
    workspace_info = metadata.get("workspace", {})
    click.echo("\nWorkspace:")
    click.echo(f"  Absolute path: {_absolute_path_text(workspace_info)}")
    relative_path = workspace_info.get("relative_path", "unknown")
    click.echo(f"  Relative path: {relative_path}")
    click.echo(f"  Resolved workspace: {recon.workspace_dir}")
    workspace_contents = workspace_info.get("contents", {})
    click.echo(f"  Feature tool: {workspace_contents.get('feature_tool', 'unknown')}")

    # Counts
    click.echo("\nReconstruction summary:")
    click.echo(f"  Images: {recon.image_count}")
    for label, value in _heavy_column_rows(
        recon.thumbnails_y_x_rgb is not None, recon.patch_bitmap_resolution
    ):
        click.echo(f"  {label}: {value}")
    for label, value in [
        _patch_surface_row(recon.patch_surface_resolution),
        *_patch_parent_rows(recon.patch_parent_point_indexes),
    ]:
        click.echo(f"  {label}: {value}")

    # Image path summarization (optional dependency)
    try:
        from .._path_summary import PathFormat, summarize_path_list

        # Image names use "/" on every platform, so the patterns do too.
        summary = summarize_path_list(recon.image_names, path_format=PathFormat.POSIX)
        click.echo("  Image paths:")
        click.echo(textwrap.indent(summary.rstrip(), "    "))
    except ImportError:
        pass

    click.echo(f"  Cameras: {recon.camera_count}")
    points_line = f"  3D points: {recon.point_count}"
    if recon.infinity_point_count:
        points_line += f"  ({recon.infinity_point_count} at infinity)"
    click.echo(points_line)
    click.echo(f"  Observations: {recon.observation_count}")

    if recon.point_count > 0:
        mean_obs = recon.observation_count / recon.point_count
        click.echo(f"  Mean observations per point: {mean_obs:.2f}")
    edges = _edges_text(recon.annotations)
    if edges is not None:
        click.echo(f"  Edges: {edges}")

    # Camera information
    # Each camera's shared intrinsics, which of them its images adjust, the
    # scanlines its images' rolling-shutter rates are read on, and how large
    # its images' radial corrections and rolling shutters are in pixels.
    per_image_adjustments = recon.per_image_adjustments
    rolling_shutter_scanlines = recon.rolling_shutter_scanlines
    correction_lines = _correction_size_lines(recon)
    click.echo("\nCameras:")
    for idx, cam in enumerate(recon.cameras):
        click.echo(f"  Camera {idx}: {cam.model} {cam.width}x{cam.height}")
        if per_image_adjustments[idx]:
            click.echo(
                "    Adjusted per image: " + ", ".join(per_image_adjustments[idx])
            )
        if rolling_shutter_scanlines[idx] is not None:
            click.echo(
                f"    Rolling-shutter scanlines: {rolling_shutter_scanlines[idx]}"
            )
        for line in correction_lines.get(idx, []):
            click.echo(f"    {line}")
        params = cam.parameters
        if params:
            keys = cam.parameter_names
            name_width = max(len(k) for k in keys)
            click.echo(f"    {'Parameter':<{name_width}}  {'Value':>14}")
            click.echo(f"    {'-' * name_width}  {'-' * 14}")
            for key in keys:
                click.echo(f"    {key:<{name_width}}  {params[key]:>14.6f}")

    # Rig information
    rfd = recon.rig_frame_data
    if rfd is not None:
        rigs_meta = rfd["rigs_metadata"]
        click.echo("\nRig configuration:")
        click.echo(f"  Rigs: {rigs_meta['rig_count']}")
        click.echo(f"  Total sensors: {rigs_meta['sensor_count']}")
        click.echo(f"  Frames: {rfd['frames_metadata']['frame_count']}")
        for rig_def in rigs_meta.get("rigs", []):
            click.echo(f"  Rig '{rig_def['name']}':")
            click.echo(f"    Sensors: {rig_def['sensor_count']}")
            click.echo(f"    Reference sensor: {rig_def['ref_sensor_name']}")
            sensor_names = rig_def.get("sensor_names", [])
            offset = rig_def.get("sensor_offset", 0)
            for i, sensor_name in enumerate(sensor_names):
                cam_idx = int(rfd["sensor_camera_indexes"][offset + i])
                is_ref = sensor_name == rig_def["ref_sensor_name"]
                ref_marker = " (ref)" if is_ref else ""
                if not is_ref:
                    t = rfd["sensor_translations_xyz"][offset + i]
                    click.echo(
                        f"    {sensor_name}{ref_marker}: camera {cam_idx}, "
                        f"translation=({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f})"
                    )
                else:
                    click.echo(f"    {sensor_name}{ref_marker}: camera {cam_idx}")
    else:
        click.echo("\nRig configuration: none")

    _print_sfmr_image_readings(recon)

    # The position range and the nearest neighbor distances are over the finite
    # points: `positions` holds a unit direction for a point at infinity, not a
    # place.
    infinity_count = recon.infinity_point_count
    finite_positions = recon.positions[~recon.point_is_at_infinity]
    left_out = f" ({infinity_count} at infinity left out)" if infinity_count else ""

    # 3D point statistics
    if recon.point_count > 0:
        errors = recon.rms_reprojection_errors

        click.echo("\n3D Point statistics:")
        if len(finite_positions) == 0:
            click.echo("  Position range: none, every point is at infinity")
        else:
            click.echo(f"  Position range{left_out}:")
            for axis, values in zip("XYZ", finite_positions.T):
                click.echo(f"    {axis}: [{values.min():.3f}, {values.max():.3f}]")
                print_histogram(values, f"{axis} distribution", show_stats=False)

        click.echo("  Reprojection error:")
        click.echo(f"    Mean: {errors.mean():.3f} pixels")
        click.echo(f"    Median: {np.median(errors):.3f} pixels")
        click.echo(f"    Min: {errors.min():.3f} pixels")
        click.echo(f"    Max: {errors.max():.3f} pixels")
        print_histogram(errors, "Error distribution", show_stats=False)

        _print_depth_reliability(recon)
        print_point_or_bearing_brief(recon)

    # Observation statistics
    if recon.point_count > 0:
        observation_counts = recon.observation_counts

        click.echo("\nObservation statistics:")
        click.echo(f"  Min observations per point: {observation_counts.min()}")
        click.echo(f"  Max observations per point: {observation_counts.max()}")
        click.echo(f"  Mean observations per point: {observation_counts.mean():.2f}")
        click.echo(
            f"  Median observations per point: {np.median(observation_counts):g}"
        )
        print_histogram(
            observation_counts, "Track length distribution", show_stats=False
        )

    # Nearest neighbor distances
    if recon.point_count > 1:
        if len(finite_positions) < 2:
            click.echo(
                "\nNearest neighbor distances: none, fewer than two points are finite"
            )
        else:
            nn_distances = KdTree3d(finite_positions).nearest_neighbor_distances()

            click.echo(f"\nNearest neighbor distances{left_out}:")
            click.echo(f"  Min: {nn_distances.min():.6f}")
            click.echo(f"  Max: {nn_distances.max():.6f}")
            click.echo(f"  Mean: {nn_distances.mean():.6f}")
            click.echo(f"  Median: {np.median(nn_distances):.6f}")
            print_histogram(nn_distances, "NN distance distribution", show_stats=False)

    click.echo("")


def _print_depth_reliability(recon: SfmrReconstruction) -> None:
    """Print per-point triangulation conditioning.

    The inverse-depth z-score (depth / σ_depth) is the scale-free reliability
    signal: low values mean the depth is statistically indistinguishable from
    infinity. The normal-matrix condition number is the cheap geometric proxy.
    Points at infinity and sub-2-view points have no finite depth and are
    excluded.
    """
    diag = recon.triangulation_diagnostics(noise_px=1.0)
    z = np.asarray(diag["inverse_depth_z"])
    cond = np.asarray(diag["condition_number"])

    finite = np.isfinite(z)
    n = int(finite.sum())
    if n == 0:
        return
    zf = z[finite]

    click.echo("  Depth reliability (finite, >=2-view points):")
    click.echo(f"    Diagnosed points: {n:,}")
    click.echo("    Inverse-depth z (depth/sigma; low => near-infinity):")
    click.echo(f"      Median: {np.median(zf):.2f}")
    click.echo(f"      Min: {zf.min():.2f}   Max: {zf.max():.2f}")
    below = int((zf < DEPTH_RELIABILITY_Z_CUTOFF).sum())
    click.echo(
        f"      Below z={DEPTH_RELIABILITY_Z_CUTOFF:g} (near-infinity): "
        f"{below:,} ({100.0 * below / n:.1f}%)"
    )
    # Clip the long tail so the histogram bins the bulk of the points usefully.
    hi = max(float(np.percentile(zf, 99)), DEPTH_RELIABILITY_Z_CUTOFF)
    print_histogram(zf, "Inverse-depth z", min_val=0.0, max_val=hi, show_stats=False)

    cond_f = cond[np.isfinite(cond)]
    if cond_f.size:
        click.echo(f"    Condition number (median): {np.median(cond_f):.1f}")


# ---------------------------------------------------------------------------
# 3D point IDs (pt3d_<hash>_<index>)
# ---------------------------------------------------------------------------


def print_point_summary(
    recon: SfmrReconstruction,
    point_index: int,
    point_id: str,
    sfmr_path: Path,
    verbose: bool = False,
) -> None:
    """Inspect a single 3D point referenced by its ``pt3d_<hash>_<index>`` ID.

    The compact summary uses only the stored reconstruction. ``--verbose`` adds
    the full triangulation analysis, which re-derives the point's observation
    rays from its inline keypoints or, without them, the workspace ``.sift``
    files (which must then be present).
    """
    xyzw = np.asarray(recon.positions_xyzw)[point_index]
    color = np.asarray(recon.colors)[point_index]
    error = float(np.asarray(recon.rms_reprojection_errors)[point_index])
    at_infinity = xyzw[3] == 0.0

    point_ids = np.asarray(recon.track_point_indexes)
    obs_images = np.asarray(recon.track_image_indexes)[point_ids == point_index]

    coord_label = "Direction" if at_infinity else "Position"
    rows = [
        ("Point", point_id),
        ("File", sfmr_path.name),
        ("Type", "at infinity (w=0)" if at_infinity else "finite (w=1)"),
        (coord_label, f"({xyzw[0]:.3f}, {xyzw[1]:.3f}, {xyzw[2]:.3f})"),
        ("Color", f"rgb({int(color[0])}, {int(color[1])}, {int(color[2])})"),
        ("Reprojection error", f"{error:.3f} px"),
        ("Observations", f"{len(obs_images)} images"),
    ]
    _print_block(rows)

    if not verbose:
        return

    with _poll_counts(echo_count) as progress:
        diag = recon.inspect_point(point_index, progress=progress)
    tp = diag["triangulated_point"]
    ev = diag["eigenvalues"]
    resolvable = diag["resolvable_distance"]
    fh = diag["finite_horizon"]

    click.echo("\nTriangulation analysis:")
    if diag["verdict"] is None:
        click.echo(
            "  Point or bearing: no verdict (no measured noise level, or too few rays)"
        )
    else:
        verdict = "finite" if diag["verdict"] == "finite" else "a bearing"
        click.echo(
            f"  Point or bearing: {verdict} at {diag['sigma_px']:.3f} px "
            f"(depth score {diag['depth_score']:.1f}, midpoint bound "
            f"{diag['midpoint_bound']:.1f}, bearing cost {diag['bearing_cost']:.1f}, "
            f"likelihood ratio {diag['depth_likelihood_ratio']:.1f})"
        )
    click.echo(f"  Triangulated point: ({tp[0]:.3f}, {tp[1]:.3f}, {tp[2]:.3f})")
    click.echo(f"  Depth along mean view direction: {diag['depth']:.2f}")
    click.echo(f"  In front of all cameras: {'yes' if diag['in_front'] else 'no'}")
    click.echo(
        f"  Condition number: {diag['condition_number']:.1f}   "
        f"eigenvalues: [{ev[0]:.3g}, {ev[1]:.3g}, {ev[2]:.3g}]"
    )
    click.echo(
        f"  Inverse-depth z: {diag['inverse_depth_z']:.2f} (sigma {diag['sigma']:.3g})"
    )
    click.echo(
        f"  Resolvable distance: {resolvable:.1f}  vs the camera extents {fh:.1f}"
    )
    click.echo(f"  Observing-camera baseline span: {diag['baseline_span']:.2f}")
    click.echo(
        f"  Ray spread (max angle to mean): {diag['max_angle_from_mean_deg']:.3f} deg"
    )

    click.echo("\n  Observations (incidence = ray angle off optical axis):")

    def incidence(o):
        return -np.inf if np.isnan(o["incidence_deg"]) else o["incidence_deg"]

    for o in sorted(diag["observations"], key=incidence, reverse=True):
        edge = "  <- near fisheye edge" if o["incidence_deg"] >= 80.0 else ""
        feature = "" if o["feature_index"] is None else f"feat {o['feature_index']}  "
        click.echo(
            f"    {o['image_name']}  {feature}"
            f"incidence {o['incidence_deg']:.1f} deg{edge}"
        )
