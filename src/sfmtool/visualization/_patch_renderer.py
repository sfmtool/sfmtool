# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Render oriented patches from a reconstruction on top of its source images.

Each finite 3D point of a reconstruction can carry an oriented planar patch (the
quad spanned by the in-plane half-extent vectors ``u``, ``v`` centred on the
point, with the point's surface normal). This module projects those quads into
every registered image and composites them onto the source frame, for visually
inspecting the reconstruction's geometry and patches.

Fill modes:

* ``texture`` -- warp the per-point RGBA patch bitmap onto the projected quad
  (requires patch bitmaps, e.g. ``sfm xform ... --add-patch-bitmaps``).
* ``normal``  -- flat-shade each quad by its world normal (``(n + 1) / 2``).
* ``flat``    -- flat-shade each quad by the point's reconstruction colour.
* ``wire``    -- outline only, no fill.

Patches are painted back-to-front (painter's algorithm); there is no true
occlusion buffer, so a distant patch can still show through a nearer one.

In a reconstruction that holds measured patch surfaces, the texture, normal
and flat modes draw each finite measured patch whose field is not flat as its
surface: ``SfmrReconstruction.render_patch_surfaces`` marches each pixel's ray
through the surfaces and gives the nearest hit per pixel, its distance, normal
and bitmap colour. That layer is composited at each pixel when the painter's
order reaches its distance, at each pixel a flat square paints: a flat square
nearer than the hit is painted over it, and a flat square behind a hit
already composited is hidden there. A reconstruction with no such patch is
drawn exactly as before.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .._filenames import flat_picture_paths
from .._output_directory import WrittenFiles, make_picture_directory
from .._sfmtool.fileio import read_image_rgb, write_image_rgb
from .._sfmtool.reconstruction import SfmrReconstruction
from .._sfmtool.geometry import CameraIntrinsics, RotQuaternion

if TYPE_CHECKING:
    from ..progress import Progress

MODES = ("texture", "normal", "flat", "wire")


class PatchRenderError(ValueError):
    """Raised when a reconstruction can't be rendered (e.g. no patch cloud)."""


def collect_patches(
    recon: SfmrReconstruction,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pull per-patch geometry into parallel numpy arrays.

    Returns ``(centers, u_vec, v_vec, normals, point_ids, w)`` where ``u_vec`` and
    ``v_vec`` are the world-space half-extent vectors (axis * half_extent), so a
    patch covers ``center + s*u_vec + t*v_vec`` for ``(s, t)`` in ``[-1, 1]^2``
    -- the same parametrisation used to render the patch bitmaps. ``w`` is the
    homogeneous weight per patch (``1.0`` finite; ``0.0`` for a point at infinity,
    whose ``center`` is a direction and corners are directions).

    Raises:
        PatchRenderError: the reconstruction carries no patch cloud.
    """
    cloud = recon.patches
    if cloud is None:
        raise PatchRenderError(
            "reconstruction has no patch cloud; produce one with "
            "`sfm xform in.sfmr out.sfmr --to-embedded-patches` (or `sfm embed-patches`)"
        )
    n = len(cloud)
    centers = np.empty((n, 3), np.float64)
    u_vec = np.empty((n, 3), np.float64)
    v_vec = np.empty((n, 3), np.float64)
    normals = np.empty((n, 3), np.float64)
    w = np.empty(n, np.float64)
    for i in range(n):
        p = cloud[i]
        hu, hv = p.half_extent
        centers[i] = p.center
        u_vec[i] = np.asarray(p.u_axis) * hu
        v_vec[i] = np.asarray(p.v_axis) * hv
        normals[i] = p.normal
        w[i] = p.w
    point_ids = np.asarray(cloud.point_indexes, dtype=np.int64)
    return centers, u_vec, v_vec, normals, point_ids, w


def _quad_corners(
    centers: np.ndarray, u_vec: np.ndarray, v_vec: np.ndarray
) -> np.ndarray:
    """World-space quad corners, shape ``(P, 4, 3)``.

    Corner order is ``(-u,-v), (+u,-v), (+u,+v), (-u,+v)`` -- ``s`` along ``u``
    and ``t`` along ``v``, both in ``[-1, 1]``. The frame is right-handed
    (``normal = u x v``); the patch raster steps bitmap rows along ``-v`` (rows
    count downward), so the texture branch flips the bitmap vertically to land
    on this ``+v``-up geometry.
    """
    return np.stack(
        [
            centers - u_vec - v_vec,
            centers + u_vec - v_vec,
            centers + u_vec + v_vec,
            centers - u_vec + v_vec,
        ],
        axis=1,
    )


def _normal_to_rgb(normals: np.ndarray) -> np.ndarray:
    """Map unit normals to RGB colours via ``(n + 1) / 2 -> [0, 255]``."""
    return (np.clip((normals + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)


def _flat_distances(
    quad_px: np.ndarray,
    region: tuple[int, int, int, int],
    centre_cam: np.ndarray,
    u_cam: np.ndarray,
    v_cam: np.ndarray,
    w: float,
) -> np.ndarray:
    """Each pixel's distance from the camera centre to a flat square, ``(h, w)``.

    ``quad_px`` are the square's projected corners in the order of
    :func:`_quad_corners`, and ``region`` the canvas box ``(x0, y0, x1, y1)``.
    A pixel's place on the square is the inverse of the homography the square
    is drawn through, so the distance belongs to the place the pixel shows.
    The camera-frame centre and half-extent vectors give the 3D point. A
    square at infinity is infinitely far everywhere.
    """
    x0, y0, x1, y1 = region
    if w == 0.0:
        return np.full((y1 - y0, x1 - x0), np.inf, np.float64)
    st = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
    m = cv2.getPerspectiveTransform(quad_px.astype(np.float32), st)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0).astype(
        np.float64
    )
    q = m.astype(np.float64) @ pts
    s, t = q[0] / q[2], q[1] / q[2]
    cam = (
        centre_cam[None, :] + s[:, None] * u_cam[None, :] + t[:, None] * v_cam[None, :]
    )
    return np.linalg.norm(cam, axis=1).reshape(y1 - y0, x1 - x0)


class _SurfaceLayer:
    """The measured surfaces' nearest hits on one canvas, composited onto it
    pixel by pixel when the painter's order reaches each hit's distance."""

    def __init__(self, render: dict, shape: tuple[int, int], color, alpha):
        h, w = shape
        self.has = np.zeros(h * w, bool)
        self.has[render["pixels"]] = True
        self.has = self.has.reshape(h, w)
        self.pending = self.has.copy()
        self.distance = np.full(h * w, np.inf, np.float64)
        self.distance[render["pixels"]] = render["distances"]
        self.distance = self.distance.reshape(h, w)
        self.color = np.zeros((h * w, 3), np.float32)
        self.color[render["pixels"]] = color
        self.color = self.color.reshape(h, w, 3)
        self.alpha = np.zeros(h * w, np.float32)
        self.alpha[render["pixels"]] = alpha
        self.alpha = self.alpha.reshape(h, w)

    def composite(self, canvas: np.ndarray, where: np.ndarray, region=None) -> None:
        """Composite the pending hits at ``where`` (a mask over ``region``, a
        canvas box ``(x0, y0, x1, y1)``, or the whole canvas) and mark them
        done."""
        x0, y0, x1, y1 = region or (0, 0, canvas.shape[1], canvas.shape[0])
        sl = (slice(y0, y1), slice(x0, x1))
        mask = where & self.pending[sl]
        if not mask.any():
            return
        a = self.alpha[sl][mask][:, None]
        view = canvas[sl]
        view[mask] = (
            view[mask].astype(np.float32) * (1 - a) + self.color[sl][mask] * a
        ).astype(np.uint8)
        self.pending[sl] &= ~mask


def _order_square(
    layer: _SurfaceLayer,
    canvas: np.ndarray,
    a: np.ndarray,
    region: tuple[int, int, int, int],
    square: tuple,
) -> np.ndarray:
    """Order one flat square against the measured surfaces' hits, by distance
    from the camera centre, at the pixels it paints, and return its opacity
    ``a`` (over the canvas box ``region``) with the pixels where it is hidden
    set to 0.

    At a pixel the square paints (``a > 0``), a pending hit farther than the
    square is composited now, so the square is painted over it. A square
    farther than a hit already composited is hidden there: a nearer square
    earlier in the painter's order brought the hit forward, and the square
    can no longer be put under it.
    """
    x0, y0, x1, y1 = region
    sl = (slice(y0, y1), slice(x0, x1))
    if not layer.has[sl].any():
        return a
    quad_px, centre_cam, u_cam, v_cam, w = square
    dist = _flat_distances(
        quad_px - [x0, y0], (0, 0, x1 - x0, y1 - y0), centre_cam, u_cam, v_cam, w
    )
    hit = layer.distance[sl]
    layer.composite(canvas, (a > 0) & (hit >= dist), region)
    hidden = layer.has[sl] & ~layer.pending[sl] & (dist > hit)
    return a * ~hidden


def _render_image(
    cam: CameraIntrinsics,
    quaternion_wxyz: np.ndarray,
    translation: np.ndarray,
    img_path: Path,
    quads_world: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    normal_rgb: np.ndarray,
    point_ids: np.ndarray,
    colors_rgb: np.ndarray,
    bitmaps: np.ndarray | None,
    patch_w: np.ndarray,
    *,
    mode: str,
    border: bool,
    border_color: tuple[int, int, int],  # (R, G, B)
    border_thickness: int,
    alpha: float,
    opaque_threshold: float | None,
    upscale: float,
    backface_cull: bool,
    surfaces: Callable[[int, int], dict] | None = None,
    point_colors: np.ndarray | None = None,
    scale: float = 1.0,
    u_vec: np.ndarray | None = None,
    v_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Composite all visible patches onto one source image; return (canvas, n).

    ``quads_world`` and ``normal_rgb`` are precomputed once by the caller (they
    do not depend on the image), so this only does the per-image projection.
    ``cam`` is the image's intrinsics, and ``quaternion_wxyz`` and
    ``translation`` its world-to-camera pose.

    ``surfaces``, given the canvas's width and height, renders the measured
    patch surfaces onto it (``SfmrReconstruction.render_patch_surfaces``).
    Where it draws no point as its surface the image is drawn exactly as with
    no ``surfaces``; otherwise the points it draws are left out of the flat
    squares and composited from its layer instead, coloured in ``flat`` mode
    by ``point_colors`` (every point's colour), with ``scale``, ``u_vec`` and
    ``v_vec`` giving each flat square's per-pixel distance.
    """
    rot = np.asarray(
        RotQuaternion.from_wxyz_array(quaternion_wxyz).to_rotation_matrix()
    )
    trans = np.asarray(translation)

    # The canvas is RGB, as read, and so are the colours drawn on it.
    canvas = read_image_rgb(img_path)
    if upscale != 1.0:
        canvas = cv2.resize(
            canvas, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC
        )
    h, w = canvas.shape[:2]

    layer = None
    is_surface = None
    if surfaces is not None and mode != "wire":
        render = surfaces(w, h)
        if len(render["surface_points"]):
            is_surface = np.isin(point_ids, render["surface_points"])
            if mode == "texture":
                color = render["colors"]
                if opaque_threshold is not None:
                    hit_alpha = (render["alphas"] > opaque_threshold) * alpha
                else:
                    hit_alpha = render["alphas"] * alpha
            else:
                if mode == "normal":
                    color = _normal_to_rgb(render["normals"].astype(np.float64))
                else:
                    color = point_colors[render["points"]]
                hit_alpha = np.full(len(render["pixels"]), alpha, np.float32)
            layer = _SurfaceLayer(render, (h, w), color.astype(np.float32), hit_alpha)
            n_surfaces = len(np.unique(render["points"]))

    p = quads_world.shape[0]
    # Homogeneous projection: a finite corner (w == 1) translates and projects as
    # a point; a point at infinity (w == 0) is a direction, so it rotates without
    # translating and projects as a ray.
    cam_pts = quads_world @ rot.T + trans * patch_w[:, None, None]  # (P, 4, 3)
    px = (
        np.asarray(cam.ray_to_pixel_batch(cam_pts.reshape(-1, 3))).reshape(p, 4, 2)
        * upscale
    )
    visible = np.isfinite(px).all(axis=(1, 2))
    # Canonical cameras look down -Z, so depth (positive in front) is -z, and a
    # square behind the image plane is not drawn (an infinity patch is in front
    # iff its ray R·d points forward). A panorama sees all round and has no such
    # plane, so its squares are ordered by their distance.
    depth = -cam_pts[:, :, 2].mean(axis=1)
    panorama = cam.model == "EQUIRECTANGULAR"
    if not panorama:
        visible &= depth > 0
    else:
        depth = np.linalg.norm(cam_pts.mean(axis=1), axis=1)
        # The left and right edges meet: a square across that seam is placed
        # whole beside its first corner and drawn at both edges.
        with np.errstate(invalid="ignore"):
            px[:, :, 0] -= w * np.round((px[:, :, 0] - px[:, :1, 0]) / w)
            # Corners all round the image enclose a pole, where a square is not
            # the four-sided region this draws.
            visible &= np.ptp(px[:, :, 0], axis=1) <= w / 2
    shifts = (0, -w, w) if panorama else (0,)

    def places(i: int) -> list[np.ndarray]:
        """Square ``i``'s corners at each place it appears on the canvas: one,
        or both edges of a panorama for a square across its seam."""
        return [
            px[i] + [dx, 0]
            for dx in shifts
            if not panorama or (px[i, :, 0].max() + dx > 0 > px[i, :, 0].min() + dx - w)
        ]

    if backface_cull:
        normal_cam = normals @ rot.T
        center_cam = centers @ rot.T + trans * patch_w[:, None]
        visible &= np.einsum("ij,ij->i", normal_cam, center_cam) < 0

    xs, ys = px[:, :, 0], px[:, :, 1]
    if visible.any():
        # Fully-invisible patches are all-NaN rows; nanmin/nanmax warn on those
        # (harmless -- they're masked out below).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xmin, xmax = np.nanmin(xs, axis=1), np.nanmax(xs, axis=1)
            ymin, ymax = np.nanmin(ys, axis=1), np.nanmax(ys, axis=1)
        # Drop patches whose projected bbox lies entirely off-frame.
        if not panorama:
            visible &= (xmax >= 0) & (xmin < w)
        visible &= (ymax >= 0) & (ymin < h)

    if is_surface is not None:
        surface_quads = np.nonzero(visible & is_surface)[0]
        visible &= ~is_surface
    idxs = np.nonzero(visible)[0]
    idxs = idxs[np.argsort(-depth[idxs])]  # painter's: far first

    def square(i: int, quad: np.ndarray) -> tuple:
        """Square ``i``'s projected corners ``quad`` and its centre and half-extent
        vectors in the camera frame, for :func:`_flat_distances`."""
        return (
            quad,
            rot @ centers[i] + trans * patch_w[i],
            rot @ (u_vec[i] * scale),
            rot @ (v_vec[i] * scale),
            patch_w[i],
        )

    drawn = set()
    for i, quad in ((i, quad) for i in idxs for quad in places(i)):
        x0, y0 = int(np.floor(quad[:, 0].min())), int(np.floor(quad[:, 1].min()))
        x1, y1 = int(np.ceil(quad[:, 0].max())), int(np.ceil(quad[:, 1].max()))
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx1 <= cx0 or cy1 <= cy0:
            continue

        if mode == "texture":
            # (R, R, 4); colour channels are RGB (the stored patch bitmap
            # follows the RGB pipeline). Bitmap rows run along -v_axis (the
            # raster reverses v to bake un-mirrored), so flip vertically to map
            # row 0 onto the +v corners of the right-handed quad.
            bmp = bitmaps[int(point_ids[i])][::-1]
            r = bmp.shape[0]
            src = np.array([[0, 0], [r, 0], [r, r], [0, r]], np.float32)
            dst = (quad - [cx0, cy0]).astype(np.float32)
            m = cv2.getPerspectiveTransform(src, dst)
            tw, th = cx1 - cx0, cy1 - cy0
            coloured = bmp[:, :, 3] > 0
            if coloured.all():
                bmp_rgb = np.ascontiguousarray(bmp[:, :, :3])
                warped = cv2.warpPerspective(bmp_rgb, m, (tw, th))
            else:
                # A texel whose alpha is 0 carries no colour, whatever its
                # colour bytes hold: the colour is interpolated over the
                # texels that carry it, so a hole neither darkens nor tints
                # the texels around it.
                weight = coloured.astype(np.float32)
                weighted = np.ascontiguousarray(bmp[:, :, :3] * weight[:, :, None])
                sums = cv2.warpPerspective(weighted, m, (tw, th))
                total = cv2.warpPerspective(weight, m, (tw, th))[:, :, None]
                warped = np.where(
                    total > 0, sums / np.maximum(total, np.float32(1e-6)), 0
                ).astype(np.float32)
            warped_a = cv2.warpPerspective(bmp[:, :, 3], m, (tw, th))
            norm_a = warped_a.astype(np.float32) / 255.0
            if opaque_threshold is not None:
                # Paint texels whose confidence exceeds the threshold at full
                # opacity; drop the rest (no confidence bleed-through).
                a = (norm_a > opaque_threshold).astype(np.float32) * alpha
            else:
                a = norm_a * alpha
            if layer is not None:
                a = _order_square(
                    layer, canvas, a, (cx0, cy0, cx1, cy1), square(i, quad)
                )
            a = a[:, :, None]
            region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            canvas[cy0:cy1, cx0:cx1] = (
                region * (1 - a) + warped.astype(np.float32) * a
            ).astype(np.uint8)
        elif mode in ("normal", "flat"):
            color = (
                tuple(int(c) for c in normal_rgb[i])
                if mode == "normal"
                else tuple(int(c) for c in colors_rgb[i])
            )
            mask = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
            cv2.fillConvexPoly(mask, np.round(quad - [cx0, cy0]).astype(np.int32), 255)
            a = mask.astype(np.float32) / 255.0 * alpha
            if layer is not None:
                a = _order_square(
                    layer, canvas, a, (cx0, cy0, cx1, cy1), square(i, quad)
                )
            a = a[:, :, None]
            region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            fill = np.empty_like(region)
            fill[:] = color
            canvas[cy0:cy1, cx0:cx1] = (region * (1 - a) + fill * a).astype(np.uint8)

        if border or mode == "wire":
            cv2.polylines(
                canvas,
                [np.round(quad).astype(np.int32)],
                isClosed=True,
                color=border_color,
                thickness=border_thickness,
                lineType=cv2.LINE_AA,
            )
        drawn.add(i)

    n_drawn = len(drawn)
    if layer is not None:
        layer.composite(canvas, np.ones((h, w), bool))
        n_drawn += n_surfaces
        if border:
            for quad in (quad for i in surface_quads for quad in places(i)):
                cv2.polylines(
                    canvas,
                    [np.round(quad).astype(np.int32)],
                    isClosed=True,
                    color=border_color,
                    thickness=border_thickness,
                    lineType=cv2.LINE_AA,
                )

    return canvas, n_drawn


def render_patches(
    recon: SfmrReconstruction,
    output_dir: Path,
    *,
    mode: str = "texture",
    border: bool = False,
    border_color: tuple[int, int, int] = (0, 255, 0),  # (R, G, B)
    border_thickness: int = 1,
    alpha: float = 1.0,
    opaque_threshold: float | None = None,
    scale: float = 1.0,
    upscale: float = 1.0,
    backface_cull: bool = True,
    image_filter: Iterable[str] | None = None,
    progress: Progress | None = None,
) -> list[tuple[str, int, Path]]:
    """Render patch overlays for every (matching) registered image.

    Args:
        recon: reconstruction carrying a patch cloud (and, for ``texture`` mode,
            per-point patch bitmaps).
        output_dir: directory for the ``<image>_<mode>.png`` outputs, a new,
            empty or already marked one, created and marked with
            :func:`sfmtool._output_directory.make_picture_directory`.
            ``<image>`` is the image name without its extension and with ``__``
            for each ``/``. When that gives two images of ``recon`` one file,
            the files are in subdirectories, as the images are.
        mode: one of :data:`MODES`.
        opaque_threshold: texture mode only. ``None`` (default) blends each texel
            by its confidence alpha (the source image bleeds through where
            confidence is low). A value in ``[0, 1]`` instead paints texels whose
            normalised confidence exceeds the threshold at full opacity and drops
            the rest -- an honest alignment check without bleed-through.
        image_filter: if given, only render images whose name contains one of
            these substrings.
        progress: A :class:`sfmtool.progress.Progress` that receives, for
            each image rendered, a phase named by the image, with the note
            ``<n> patches -> <file>`` once its file is written, its path
            relative to ``output_dir``, and
            after it a count of the ``images`` rendered of those matching
            ``image_filter``. The patch surfaces are rendered under the
            image's phase. Cancelling it stops the run at the next image, or
            in the surface render, with ``InterruptedError``.

    Returns:
        ``(image_name, n_patches_drawn, output_path)`` for each rendered image.

    Raises:
        PatchRenderError: no patch cloud, or ``texture`` mode without bitmaps.
        ValueError: ``output_dir`` holds files and is not marked, or
            an image's file would replace that of another, since their
            names differ only in letter case and the file system does not tell
            them apart. The files of the images before it are left.
    """
    if mode not in MODES:
        raise PatchRenderError(
            f"unknown mode {mode!r} (expected one of {', '.join(MODES)})"
        )

    centers, u_vec, v_vec, normals, point_ids, w = collect_patches(recon)
    colors_rgb = np.asarray(recon.colors)[point_ids]
    bitmaps = recon.patch_bitmaps
    if bitmaps is not None:
        bitmaps = np.asarray(bitmaps)
    if mode == "texture" and bitmaps is None:
        raise PatchRenderError(
            "texture mode needs per-point patch bitmaps; add them with "
            "`sfm xform --add-patch-bitmaps`, or pick --mode normal/flat/wire"
        )

    # Precompute everything that doesn't depend on the image: the scaled quad
    # corners and the per-patch normal colours.
    quads_world = _quad_corners(centers, u_vec * scale, v_vec * scale)
    normal_rgb = _normal_to_rgb(normals)

    output_dir = Path(output_dir)
    make_picture_directory(output_dir)

    # Read each getter once, outside the loop.
    workspace_dir = Path(recon.workspace_dir)
    quaternions = recon.quaternions_wxyz
    translations = recon.translations
    point_colors = np.asarray(recon.colors)

    # From every image, so that `image_filter` does not change an image's file.
    image_names = recon.image_names
    output_paths = flat_picture_paths(image_names, lambda stem: f"{stem}_{mode}.png")
    written = WrittenFiles()

    def render_one(idx: int, name: str, phase: Progress | None) -> tuple[Path, int]:
        """Render image ``idx`` and write it, returning its file and the
        number of patches drawn."""
        out_path = output_dir / output_paths[name]
        written.require_not_written(out_path, what=f"The render of {name}")

        def surfaces(width: int, height: int) -> dict:
            return recon.render_patch_surfaces(
                idx,
                width=width,
                height=height,
                pixel_scale=upscale,
                patch_scale=scale,
                color=mode == "texture",
                both_sides=not backface_cull,
                progress=phase,
            )

        canvas, n_drawn = _render_image(
            recon.image_intrinsics(idx),
            quaternions[idx],
            translations[idx],
            workspace_dir / name,
            quads_world,
            centers,
            normals,
            normal_rgb,
            point_ids,
            colors_rgb,
            bitmaps,
            w,
            mode=mode,
            border=border,
            border_color=border_color,
            border_thickness=border_thickness,
            alpha=alpha,
            opaque_threshold=opaque_threshold,
            upscale=upscale,
            backface_cull=backface_cull,
            surfaces=surfaces,
            point_colors=point_colors,
            scale=scale,
            u_vec=u_vec,
            v_vec=v_vec,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_image_rgb(out_path, canvas)
        written.add(out_path)
        return out_path, n_drawn

    selected = [
        (idx, name)
        for idx, name in enumerate(image_names)
        if not image_filter or any(s in name for s in image_filter)
    ]
    results: list[tuple[str, int, Path]] = []
    for done, (idx, name) in enumerate(selected):
        if progress is None:
            out_path, n_drawn = render_one(idx, name, None)
        else:
            progress.check_cancel()
            with progress.phase(name) as phase:
                out_path, n_drawn = render_one(idx, name, phase)
                phase.note(f"{n_drawn} patches -> {output_paths[name]}")
            progress.count(done + 1, len(selected), "images")
        results.append((name, n_drawn, out_path))
    return results
