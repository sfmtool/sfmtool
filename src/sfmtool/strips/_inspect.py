# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Render chosen points of a single reconstruction as patch strips.

This backs ``sfm inspect --strips``. Given an explicit list of points (by
``pt3d_<hash>_<index>`` id or point-index range expression), each point is laid
out as one montage row: ``labels | reference patch | per-view observation
strip``, for visually evaluating point quality.

The surfel rendering and NCC scoring reuse the ``compare --strips`` engine
(``_SolveStrips``); the montage layout lives in ``_montage``. How each feature
source is prepared is described in ``specs/cli/reconstruction/inspect-command.md``
§ "Feature source".
"""

from __future__ import annotations

import re
from pathlib import Path

import click
import numpy as np

from .._sfmtool.patches import ImagePyramidSet
from .._sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from ._solve import _SolveStrips
from ._montage import PointRow, assemble_point_strips

# Render constants shared with the comparison montage (not user-facing knobs).
_PATCH = 32  # surfel patch render resolution (px)
_EXTENT_FACTOR = 2.5  # PatchCloud half-extent as a multiple of feature size
_DISP = 72  # tile size shown when --context is 0
_BITMAP_RESOLUTION = 24  # stored bitmap grid rendered for the refined points

# A 3D point ID: pt3d_<8 hex chars of the .sfmr content hash>_<point index>.
_POINT_ID_RE = re.compile(r"^pt3d_([0-9a-fA-F]{8})_(\d+)$")


def parse_point_specs(recon: SfmrReconstruction, specs: list[str]) -> list[int]:
    """Resolve ``specs`` to an ordered, de-duplicated list of point indexes.

    Each spec is either a ``pt3d_<hash>_<index>`` id (whose ``<hash>`` must match
    this reconstruction's content hash) or a point-index range expression (e.g.
    ``5``, ``5-12``, ``1,4,7``). Indexes are kept in the order the specs list
    them; out-of-range indexes and id/hash mismatches raise ``click.UsageError``.
    """
    from .._sfmtool.reconstruction import RangeExpr

    hash8 = recon.content_xxh128[:8].lower()
    n = recon.point_count
    out: list[int] = []
    seen: set[int] = set()

    def add(idx: int, origin: str) -> None:
        if not 0 <= idx < n:
            raise click.UsageError(
                f"point index {idx} (from {origin!r}) is out of range — this "
                f"reconstruction has {n} points (valid 0..{n - 1})."
            )
        if idx not in seen:
            seen.add(idx)
            out.append(idx)

    for spec in specs:
        match = _POINT_ID_RE.match(spec)
        if match is not None:
            spec_hash = match.group(1).lower()
            if spec_hash != hash8:
                raise click.UsageError(
                    f"point id {spec!r} is not for this reconstruction — its ids "
                    f"begin pt3d_{hash8}_ (got hash {spec_hash})."
                )
            add(int(match.group(2)), spec)
            continue
        try:
            numbers = list(RangeExpr(spec))
        except Exception:
            raise click.UsageError(
                f"invalid point spec {spec!r}: expected a pt3d_<hash>_<index> id "
                "or a point-index range expression (e.g. '5', '5-12', '1,4,7')."
            )
        if not numbers:
            raise click.UsageError(f"point spec {spec!r} selected no points.")
        for idx in numbers:
            add(int(idx), spec)

    if not out:
        raise click.UsageError("no points specified for --strips.")
    return out


def _prepare_from_sift(
    recon: SfmrReconstruction,
    point_indexes: list[int],
    at_infinity: np.ndarray,
    cache=None,
) -> tuple[SfmrReconstruction, ImagePyramidSet]:
    """Convert a ``sift_files`` recon to ``embedded_patches``, turn the listed
    finite points' patches to their grown-plane normals and render the turned
    points' patch bitmaps. Returns the prepared recon and its photographs, read
    through ``cache`` (so the renderer reads them through the same set)."""
    from .. import ops
    from ..xform import ToEmbeddedPatchesTransform

    # At the strips' own size (a full edge of twice the half-extent factor),
    # not the embedded-patch default, so the tiles are the strips' size.
    emb = ToEmbeddedPatchesTransform(extent_value=2.0 * _EXTENT_FACTOR).apply(recon)
    images = ImagePyramidSet.read(emb, cache=cache)

    # Points at infinity keep their fixed normal; refine only the listed finite
    # points (keeping the work proportional to what is rendered).
    finite_listed = [int(p) for p in point_indexes if not at_infinity[p]]
    if not finite_listed or emb.patches is None:
        return emb, images

    print(f"  --strips: refining normals for {len(finite_listed)} listed point(s)...")
    try:
        done = ops.run(
            "refine_all_normals",
            EditedReconstruction(emb),
            {
                "normal": {"op": "grown_plane_normal"},
                "point_indexes": finite_listed,
            },
            images=images,
        )
    except ValueError as e:
        print(f"  --strips: kept the stored normals ({e})")
        return emb, images
    refined, report = done.reconstruction.materialize()[0], done.values
    agreement = report["mean_agreement"]
    agreement_text = "n/a" if agreement is None else f"{agreement:.2f}"
    print(
        f"  --strips: turned {report['turned']} of {report['read']} normals, "
        f"mean agreement {agreement_text}"
    )
    # The converted value stores no bitmaps, so the run wrote none; it did write
    # each turned point's reference observation. Render just those points'
    # bitmaps there, at the turned frames, for the reference patch; the other
    # points get zero rows and fall back to the cross-view consensus.
    bitmaps, references = refined.patches.render_bitmaps(
        refined, images, resolution=_BITMAP_RESOLUTION, referenced_only=True
    )
    prepared = refined.clone_with_changes(
        patch_bitmaps=bitmaps, reference_observations=references
    )
    return prepared, images


def render_inspect_strips(
    recon: SfmrReconstruction,
    point_indexes: list[int],
    out_path: str | Path,
    *,
    max_views: int = 8,
    context: float = 1.0,
) -> str | None:
    """Render the listed points as a single-reconstruction patch-strip montage
    written to ``out_path``. Returns the written path, or ``None`` if no listed
    point could be rendered.

    ``recon`` must be ``sift_files`` (converted here, its listed points' normals refined) or
    ``embedded_patches`` (rendered as stored). ``max_views`` caps the observation
    tiles per point (0 = all). ``context`` pads each observation tile with that
    fraction of extra field of view around the patch (1.0 = +100%) and boxes the
    patch extent; 0 renders tight, borderless tiles. The reference patch always
    renders tight.
    """
    from .._photograph_cache_report import photograph_cache_lines
    from ..photographs import PhotographCache

    hash8 = recon.content_xxh128[:8].lower()
    at_infinity = np.asarray(recon.point_is_at_infinity)
    source = recon.feature_source
    if source not in ("sift_files", "embedded_patches"):
        raise click.UsageError(
            f"--strips needs a sift_files or embedded_patches reconstruction "
            f"(this one is {source})."
        )

    # Every photograph the run reads goes through this one cache, as the
    # viewer reads them: in core it keeps the photographs' tiles under its
    # budget, and out of core it reads the mip level files.
    cache = PhotographCache()
    if source == "sift_files":
        prepared, images = _prepare_from_sift(recon, point_indexes, at_infinity, cache)
    else:
        prepared, images = recon, None

    engine = _SolveStrips(
        prepared,
        prepared.workspace_dir,
        patch=_PATCH,
        extent_factor=_EXTENT_FACTOR,
        exclude_points_at_infinity=False,
        cache=cache,
    )
    if images is not None:
        engine.prime_images(images)

    cap = max_views or None
    # `context` is a fraction of extra field of view around the patch; turn it
    # into the absolute render resolution `strip()` expects (must exceed _PATCH).
    context_px = round(_PATCH * (1.0 + context)) if context > 0 else 0
    ctx = context_px if context_px > _PATCH else 0
    # Grow the display tile with the context so the patch portion stays ~_DISP
    # and the padding is added around it.
    tile = round(_DISP * (1.0 + context)) if ctx else _DISP
    # The reference patch renders tight; size it so the patch matches the scale
    # of the boxed patch region inside each context-padded observation tile.
    ref_tile = round(tile * _PATCH / ctx) if ctx else tile

    rows: list[PointRow] = []
    skipped: list[int] = []
    for idx in point_indexes:
        strip = engine.strip(
            idx,
            tile=tile,
            max_views=cap,
            context=ctx or None,
            annotate=True,
            normal_dot=True,
        )
        ref = engine.reference_patch(idx, tile=ref_tile, max_views=cap)
        if strip is None or ref is None:
            skipped.append(idx)
            continue
        strip_img, ncc, shown = strip
        total = len(engine.obs.get(idx, []))
        views_note = f"{shown}/{total}v" if shown < total else f"{shown}v"
        if at_infinity[idx]:
            labels = [
                f"pt3d_{hash8}_{idx}",
                f"infinity NCC{ncc:+.2f}",
                views_note,
            ]
        else:
            labels = [
                f"pt3d_{hash8}_{idx}",
                f"finite NCC{ncc:+.2f}",
                f"a{engine.tri_angle(idx):.0f}  {views_note}",
            ]
        rows.append((labels, ref, strip_img))

    paths = engine.photograph_paths()
    if paths:
        for line in photograph_cache_lines(cache, paths):
            print(f"  --strips: {line}")
    if skipped:
        print(f"  --strips: skipped {len(skipped)} point(s) with no observations")
    if not rows:
        print("  --strips: no listed points could be rendered")
        return None

    suffix = "   green box = patch extent" if ctx else ""
    title = f"point strips - {Path(out_path).name}  ({len(rows)} points, {source})"
    legend = [
        "left: reference patch (stored bitmap if present, else cross-view consensus)",
        "right tiles -- top: image index;  bottom: n = NCC vs other views, "
        "e = reprojection error px",
        f"NCC = mean pairwise photoconsistency, a = triangulation angle (deg){suffix}",
        "magenta dot = view obliquity (centre = fronto-parallel, box edge = grazing)",
    ]
    width, height = assemble_point_strips(
        out_path, rows, title=title, legend=legend, tile=tile
    )
    print(f"  --strips: wrote {out_path} ({width}x{height}, {len(rows)} points)")
    return str(out_path)
