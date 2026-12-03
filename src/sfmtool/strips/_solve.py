# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-reconstruction surfel engine for the ``compare --strips`` montage.

``_SolveStrips`` wraps one reconstruction and renders any of its points as an
oriented-surfel patch strip (one tile per observing view), and exposes the
per-point quantities the montage ranks on (triangulation angle, image radius,
keypoint feature size, world footprint). The ranking, row selection, and montage
assembly live in ``_compare``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ._ncc import gauss_window, render_track_strip
from .._sfmtool.reconstruction import SfmrReconstruction
from .._sfmtool.patches import ImagePyramidSet, OrientedPatch, PatchCloud
from .._sfmtool.geometry import RigidTransform
from .._sfmtool.flow import WarpMap

# One rendered strip: (strip image, mean pairwise NCC, number of views shown).
Strip = tuple[np.ndarray, float, int]


def _corner_label(tile: np.ndarray, text: str) -> None:
    """Draw a small yellow label in the bottom-left of ``tile`` (in place)."""
    cv2.putText(
        tile,
        text,
        (3, tile.shape[0] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (255, 255, 0),  # yellow
        1,
        cv2.LINE_AA,
    )


class _SolveStrips:
    """Renders one reconstruction's points as oriented-surfel patch strips.

    Reads its photographs through ``cache``, a ``PhotographCache`` the command
    makes for the run and shares between the reconstructions it renders, so a
    photograph two of them read is decoded, or has its mipmap made, once. A
    strip reads a photograph only when it renders a view of it, one at a time,
    and the normal refinement reads every photograph of the reconstruction.
    """

    def __init__(
        self,
        recon: SfmrReconstruction,
        workspace,
        *,
        patch: int,
        extent_factor: float,
        k_neighbors: int = 12,
        exclude_points_at_infinity: bool = True,
        cache=None,
    ) -> None:
        self.recon = recon
        self.workspace = workspace
        self.cache = cache
        self.patch = patch
        self.extent_factor = extent_factor
        self.names = list(recon.image_names)
        self.positions = np.asarray(recon.positions, np.float64)
        quats = np.asarray(recon.quaternions_wxyz, np.float64)
        trans = np.asarray(recon.translations, np.float64)
        self.cam_of = [recon.image_intrinsics(i) for i in range(len(self.names))]
        self.pose_of = [
            RigidTransform.from_wxyz_translation(quats[i].tolist(), trans[i].tolist())
            for i in range(len(self.names))
        ]
        self.rot_of = [
            np.asarray(self.pose_of[i].to_rotation_matrix(), np.float64)
            for i in range(len(self.names))
        ]
        # World-space camera centers (center = -R^T t for x_cam = R x_world + t).
        self.centers = [-self.rot_of[i].T @ trans[i] for i in range(len(self.names))]
        # The set each image index reads its photograph from, with its index
        # in that set: one photograph read on its own, or the set of every
        # photograph once the refinement or a caller has read it.
        self._views: dict[int, tuple[ImagePyramidSet, int]] = {}
        self._all: ImagePyramidSet | None = None
        self._feat_sizes: dict[int, np.ndarray] = {}
        # Stored per-point RGBA patch bitmaps (embedded_patches with bitmaps),
        # indexed by 3D-point id; None when the recon carries no bitmaps. Used as
        # the reference patch when present (see `reference_patch`).
        bitmaps = recon.patch_bitmaps
        self._bitmaps = np.asarray(bitmaps) if bitmaps is not None else None

        # An embedded_patches recon already carries a per-point patch frame (with
        # its sizing baked in); read it back rather than re-deriving extents from
        # keypoint scales (which embedded keypoints don't carry). A sift_files
        # recon has no stored frame, so build one — sizing the extent from the
        # .sift feature sizes. `compare --strips` excludes points at infinity (it
        # cannot render a cross-recon surfel for them); `inspect --strips` keeps
        # them and renders each as a tangent-sphere infinity patch.
        stored = recon.patches
        if stored is not None:
            self.cloud = stored
        else:
            self.cloud = PatchCloud.from_reconstruction(
                recon,
                normal="stored",
                k_neighbors=k_neighbors,
                extent_value=extent_factor,
                exclude_points_at_infinity=exclude_points_at_infinity,
            )
        self._cloud_index = {int(p): i for i, p in enumerate(self.cloud.point_indexes)}
        # Grown-plane normals `refine` turned, by point index; they take the place
        # of the cloud's stored normal when the strips render.
        self._refined_normals: dict[int, np.ndarray] = {}

        self.obs: dict[int, list[int]] = {}
        # Per-observation (image_index, feature_index) for feature-size lookups.
        # `track_feature_indexes` is sift_files-only (None on embedded_patches),
        # and only the feature-size/world-size rankings need it, so build feat_obs
        # only when it's present.
        self.feat_obs: dict[int, list[tuple[int, int]]] = {}
        track_feats = recon.track_feature_indexes
        feats = np.asarray(track_feats).tolist() if track_feats is not None else None
        # Per-observation 2D keypoint, keyed by (point, image), for per-observation
        # reprojection error. `keypoints_xy` is None only on a sift_files recon
        # whose `.sift` files could not supply it; then reprojection error is
        # unavailable.
        kxy = recon.keypoints_xy
        kxy = np.asarray(kxy, np.float64) if kxy is not None else None
        self.kpt_obs: dict[int, dict[int, tuple[float, float]]] = {}
        for k, (pid, im) in enumerate(
            zip(
                np.asarray(recon.track_point_indexes).tolist(),
                np.asarray(recon.track_image_indexes).tolist(),
            )
        ):
            lst = self.obs.setdefault(int(pid), [])
            if im not in lst:
                lst.append(int(im))
            if feats is not None:
                self.feat_obs.setdefault(int(pid), []).append((int(im), int(feats[k])))
            if kxy is not None:
                self.kpt_obs.setdefault(int(pid), {})[int(im)] = (
                    float(kxy[k, 0]),
                    float(kxy[k, 1]),
                )

    def photograph_paths(self) -> list[Path]:
        """The paths of the photographs this engine has read."""
        return [Path(self.workspace) / self.names[i] for i in sorted(self._views)]

    def _read(self, recon_or_paths) -> ImagePyramidSet:
        """Read a list of photograph paths, or the reconstruction's photographs
        under this engine's workspace, through the cache."""
        is_recon = not isinstance(recon_or_paths, list)
        workspace_dir = self.workspace if is_recon else None
        try:
            return ImagePyramidSet.read(
                recon_or_paths, workspace_dir=workspace_dir, cache=self.cache
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"{e}. --strips renders patches from each reconstruction's "
                "workspace images; ensure that workspace is present alongside "
                "the .sfmr."
            ) from e

    def _view(self, i: int) -> tuple[ImagePyramidSet, int]:
        """The set image ``i``'s photograph is read from and its index there."""
        if i not in self._views:
            self._views[i] = (self._read([Path(self.workspace) / self.names[i]]), 0)
        return self._views[i]

    def photographs(self) -> ImagePyramidSet:
        """Every photograph of the reconstruction, read through the cache once."""
        if self._all is None:
            self.prime_images(self._read(self.recon))
        return self._all

    def prime_images(self, images: ImagePyramidSet) -> None:
        """Render from ``images``, the set of every photograph (parallel to
        ``recon.image_names``), so a caller that read them for refinement
        reads them through the same set."""
        self._all = images
        self._views = {i: (images, i) for i in range(len(images))}

    def refine(self, point_ids) -> float:
        """Turn the listed points to their grown-plane normals and return the
        mean agreement over the turned ones (``nan`` when none has one).

        Runs ``sfmtool.bench.refine_normals`` on the listed points, converting a
        ``sift_files`` recon to ``embedded_patches`` first, since the run reads
        each point's patch frame and keypoints. The strips then render each
        turned point at its new normal; a point the run did not turn keeps its
        stored one. Raises ``ValueError`` with the run's sentence when it refuses
        the reconstruction, leaving every normal as stored.
        """
        from ..bench import refine_normals

        recon = self.recon
        if recon.feature_source == "sift_files":
            # At the strips' own size, the size their tiles are cut at, not the
            # embedded-patch default.
            recon = recon.to_embedded_patches(extent_value=self.extent_factor)
        images = self.photographs()
        refined, report = refine_normals(
            recon, images, point_indexes=[int(p) for p in point_ids]
        )
        normals = np.asarray(refined.normals, np.float64)
        for point in report["points"]:
            if point["outcome"] == "turned":
                pid = int(point["index"])
                self._refined_normals[pid] = normals[pid]
        return float(report["mean_agreement"])

    def _normal(self, pid: int) -> np.ndarray:
        refined = self._refined_normals.get(int(pid))
        if refined is not None:
            return refined
        i = self._cloud_index.get(int(pid))
        if i is None:
            return np.array([0.0, 0.0, 1.0])
        n = np.asarray(self.cloud[i].normal, np.float64)
        return n if np.linalg.norm(n) > 0.5 else np.array([0.0, 0.0, 1.0])

    def _half(self, pid: int) -> float:
        i = self._cloud_index.get(int(pid))
        return float(self.cloud[i].half_extent[0]) if i is not None else 1e-2

    def _w(self, pid: int) -> float:
        """Homogeneous weight of the point's patch: ``1.0`` finite, ``0.0`` at
        infinity (a direction rather than a position)."""
        i = self._cloud_index.get(int(pid))
        return float(self.cloud[i].w) if i is not None else 1.0

    def _oriented_patch(self, pid: int, *, up: np.ndarray, ext: float) -> OrientedPatch:
        """Build the surfel for ``pid``: a finite oriented patch, or a
        tangent-sphere patch when the point is at infinity (``w == 0``)."""
        center = self.positions[int(pid)]
        if self._w(pid) == 0.0:
            return OrientedPatch.from_infinity_direction(
                center.tolist(), up.tolist(), [ext, ext]
            )
        return OrientedPatch.from_center_normal(
            center.tolist(), self._normal(pid).tolist(), up.tolist(), [ext, ext]
        )

    def _render_view(self, patch: OrientedPatch, i: int, res: int) -> np.ndarray:
        """Render image ``i``'s ``res``x``res`` tile of ``patch`` as float32."""
        wm = WarpMap.from_patch(patch, self.cam_of[i], self.pose_of[i], res)
        images, index = self._view(i)
        return np.asarray(wm.remap_bilinear(images, image_index=index), np.float32)

    def _stored_bitmap(self, pid: int) -> np.ndarray | None:
        """The stored patch bitmap for ``pid`` (RGBA, colour channels RGB), the
        colour of each texel whose alpha is 0 set to 0, since such a texel
        carries no colour whatever its colour bytes hold; ``None`` if the recon
        carries no bitmap for it, or none of its texels carries colour."""
        if self._bitmaps is None or not (0 <= int(pid) < len(self._bitmaps)):
            return None
        bmp = self._bitmaps[int(pid)]
        if bmp.ndim == 3 and bmp.shape[-1] == 4:
            coloured = bmp[..., 3] > 0
            if not coloured.any():
                return None
            return np.where(coloured[..., None], bmp, 0).astype(np.uint8)
        return bmp if bmp.any() else None

    def _bitmap_ref_tile(self, bmp: np.ndarray, tile: int) -> np.ndarray:
        """Reference tile for a stored bitmap: the RGB patch rendered *without*
        alpha blending, and — when the bitmap carries an alpha channel — its alpha
        shown as a grayscale tile beside it.

        The stored colour channels are RGB, as the montage is."""
        if bmp.ndim == 3:
            color = np.ascontiguousarray(bmp[..., :3])
        else:
            color = cv2.cvtColor(bmp, cv2.COLOR_GRAY2RGB)
        rgb_t = cv2.resize(color, (tile, tile), interpolation=cv2.INTER_NEAREST)
        _corner_label(rgb_t, "rgb")
        if not (bmp.ndim == 3 and bmp.shape[-1] == 4):
            return rgb_t
        alpha = cv2.cvtColor(np.ascontiguousarray(bmp[..., 3]), cv2.COLOR_GRAY2RGB)
        a_t = cv2.resize(alpha, (tile, tile), interpolation=cv2.INTER_NEAREST)
        _corner_label(a_t, "A")
        sep = np.full((tile, 2, 3), 60, np.uint8)
        return np.hstack([rgb_t, sep, a_t])

    def reference_patch(
        self, pid: int, *, tile: int, max_views: int | None = None
    ) -> np.ndarray | None:
        """Render the point's reference patch as an RGB tile (``tile`` tall).

        For a stored bitmap, the un-blended RGB patch plus its alpha as a
        grayscale tile beside it (so the tile is wider than it is tall).
        Otherwise the cross-view consensus: the mean of the point's per-view core
        patches rendered at the surfel orientation, a single ``tile``x``tile``
        square. ``None`` if the point has no observations and no stored bitmap.
        """
        pid = int(pid)
        bmp = self._stored_bitmap(pid)
        if bmp is not None:
            return self._bitmap_ref_tile(bmp, tile)
        obs_imgs = sorted(self.obs.get(pid, []))
        if not obs_imgs:
            return None
        if max_views and len(obs_imgs) > max_views:
            sel = np.linspace(0, len(obs_imgs) - 1, max_views).round().astype(int)
            obs_imgs = [obs_imgs[i] for i in dict.fromkeys(sel.tolist())]
        up = self.rot_of[obs_imgs[0]].T @ np.array([0.0, 1.0, 0.0])
        patch = self._oriented_patch(pid, up=up, ext=self._half(pid))
        cores = [self._render_view(patch, i, self.patch) for i in obs_imgs]
        mean = np.stack([np.asarray(c, np.float64) for c in cores]).mean(0)
        p8 = np.clip(mean, 0, 255).astype(np.uint8)
        # `cores` are RGB, rendered from the RGB source images, as the montage is.
        rgb = p8 if p8.ndim == 3 else cv2.cvtColor(p8, cv2.COLOR_GRAY2RGB)
        return cv2.resize(rgb, (tile, tile), interpolation=cv2.INTER_NEAREST)

    def tri_angle(self, pid: int) -> float:
        """Max angle (degrees) between viewing rays to this point — its
        triangulation angle. Small angles mean the point's depth is weakly
        constrained (little parallax)."""
        center = self.positions[int(pid)]
        rays = []
        for i in set(self.obs.get(int(pid), [])):
            v = center - self.centers[i]
            n = np.linalg.norm(v)
            if n > 1e-9:
                rays.append(v / n)
        if len(rays) < 2:
            return 0.0
        rays = np.array(rays)
        cosines = np.clip(rays @ rays.T, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosines.min())))

    def image_radius(self, pid: int) -> float:
        """Median image-plane radius of the point's projections, normalized to
        the image half-diagonal (0 = principal point, ~1 = corner). Large values
        are peripheral points, where lens distortion matters most."""
        center = self.positions[int(pid)]
        radii = []
        for i in set(self.obs.get(int(pid), [])):
            pc = self.rot_of[i] @ (center - self.centers[i])
            # Canonical cameras look down -Z, so in-front depth is -z.
            depth = -pc[2]
            if depth <= 1e-9:
                continue
            cam = self.cam_of[i]
            u, v = cam.project(pc[0] / depth, pc[1] / depth)
            cx, cy = cam.principal_point
            half_diag = 0.5 * float(np.hypot(cam.width, cam.height))
            radii.append(float(np.hypot(u - cx, v - cy)) / half_diag)
        return float(np.median(radii)) if radii else 0.0

    def reproj_error(self, pid: int, i: int) -> float:
        """Reprojection error (px) of point ``pid`` in image ``i``: the distance
        between the point's projection and its stored 2D keypoint. ``nan`` when
        the recon carries no keypoint for the observation or the point is behind
        the camera. For a point at infinity (``w == 0``) the camera-frame point is
        ``R · direction`` (no translation)."""
        kpt = self.kpt_obs.get(int(pid), {}).get(int(i))
        if kpt is None:
            return float("nan")
        center = self.positions[int(pid)]
        if self._w(pid) == 0.0:
            pc = self.rot_of[i] @ center
        else:
            pc = self.rot_of[i] @ (center - self.centers[i])
        # Canonical cameras look down -Z, so in-front depth is -z.
        depth = -pc[2]
        if depth <= 1e-9:
            return float("nan")
        u, v = self.cam_of[i].project(pc[0] / depth, pc[1] / depth)
        return float(np.hypot(u - kpt[0], v - kpt[1]))

    def _image_feature_sizes(self, i: int) -> np.ndarray:
        """Per-keypoint image-plane feature size (pixels) for image ``i``,
        loaded from its .sift file and cached."""
        if i not in self._feat_sizes:
            from sfmtool.sift.file import feature_size, get_sift_path_from_recon
            from sfmtool.fileio import SiftFile

            path = get_sift_path_from_recon(self.recon, self.names[i])
            try:
                shapes = np.asarray(SiftFile(path).read_affine_shapes())
            except (FileNotFoundError, OSError) as e:
                raise FileNotFoundError(
                    f"Cannot read SIFT features for '{self.names[i]}' at {path}. "
                    "The feature-size / world-size strip rankings need each "
                    "reconstruction's .sift files in its workspace."
                ) from e
            self._feat_sizes[i] = feature_size(shapes)
        return self._feat_sizes[i]

    def feature_size_px(self, pid: int) -> float:
        """Median image-plane feature size (keypoint diameter proxy, in pixels)
        over the point's observations. Large features are coarse/blurry blobs;
        small features are fine, sharply localized corners."""
        sizes = []
        for im, feat in self.feat_obs.get(int(pid), []):
            fs = self._image_feature_sizes(im)
            if 0 <= feat < len(fs):
                sizes.append(float(fs[feat]))
        return float(np.median(sizes)) if sizes else 0.0

    def world_feature_size(self, pid: int) -> float:
        """Median metric footprint of the point's features: image feature size
        scaled by depth / focal length, i.e. the world-space extent each
        keypoint covers on the surface (gauge-dependent, but consistent within
        this reconstruction)."""
        center = self.positions[int(pid)]
        vals = []
        for im, feat in self.feat_obs.get(int(pid), []):
            fs = self._image_feature_sizes(im)
            if not (0 <= feat < len(fs)):
                continue
            pc = self.rot_of[im] @ (center - self.centers[im])
            focal = float(np.mean(self.cam_of[im].focal_lengths))
            # Canonical cameras look down -Z, so in-front depth is -z.
            depth = -float(pc[2])
            if depth <= 1e-9 or focal <= 0:
                continue
            vals.append(float(fs[feat]) * depth / focal)
        return float(np.median(vals)) if vals else 0.0

    def strip(
        self,
        pid: int,
        *,
        tile: int,
        max_views: int | None = None,
        context: int | None = None,
        annotate: bool = False,
        normal_dot: bool = False,
    ) -> Strip | None:
        """Render point ``pid`` as a patch strip; ``(strip, mean_ncc, n)`` or None.

        With ``context`` (in pixels, ``> patch``) each tile renders a wider
        ``context``x``context`` window around the point at the same sampling
        density, with a 1px box marking the validated extent; NCC is still scored
        on that inner region.

        With ``annotate`` each tile is also labeled with that observation's NCC
        against the other views and its reprojection error (px).

        With ``normal_dot`` each tile gets an obliquity marker (see
        ``render_track_strip``): the unit vector from the patch centre toward that
        view's camera, projected onto the patch tangent plane, drawn as a dot on
        the patch-extent box — centre = fronto-parallel, edge = grazing view.
        Points at infinity (``w == 0``) have no finite camera-to-surface vector,
        so they get no marker.
        """
        obs_imgs = sorted(self.obs.get(int(pid), []))
        if not obs_imgs:
            return None
        if max_views and len(obs_imgs) > max_views:
            # Evenly-spaced representative subset of the sorted views so the
            # columns stay compact (already deduplicated when self.obs is built).
            sel = np.linspace(0, len(obs_imgs) - 1, max_views).round().astype(int)
            obs_imgs = [obs_imgs[i] for i in dict.fromkeys(sel.tolist())]
        up = self.rot_of[obs_imgs[0]].T @ np.array([0.0, 1.0, 0.0])

        if context and context > self.patch:
            render_res = context
            ext = self._half(pid) * (context / self.patch)
            inner = ((context - self.patch) // 2, self.patch)
        else:
            render_res = self.patch
            ext = self._half(pid)
            inner = None
        patch = self._oriented_patch(pid, up=up, ext=ext)

        def patch_of(i: int) -> np.ndarray:
            return self._render_view(patch, i, render_res)

        reproj = [self.reproj_error(pid, i) for i in obs_imgs] if annotate else None
        normal_offsets = (
            self._normal_offsets(pid, patch, obs_imgs) if normal_dot else None
        )
        w = gauss_window(self.patch)
        return render_track_strip(
            obs_imgs,
            patch_of,
            w,
            tile=tile,
            inner=inner,
            reproj_errs=reproj,
            per_view_scores=annotate,
            normal_offsets=normal_offsets,
        )

    def _normal_offsets(
        self, pid: int, patch: OrientedPatch, obs_imgs: list[int]
    ) -> list[tuple[float, float] | None]:
        """Per-view obliquity offsets ``(s, t)`` in the *displayed tile* frame:
        the unit vector from the patch centre toward each view's camera, projected
        onto ``(u_axis, -v_axis)``. The tile's ``+x`` is ``+u_axis`` and its
        ``+y`` (downward) is ``-v_axis`` -- the raster reverses ``v`` -- so ``t``
        projects onto ``-v_axis`` to land the dot on the same side of the tile as
        the camera. ``(0, 0)`` is a fronto-parallel view (camera on the surface
        normal); ``|(s, t)| -> 1`` as the view grazes the surface. The half-edge
        scaling cancels, so this is just the tangential part of the unit view
        direction. ``None`` for a point at infinity (no finite camera-to-surface
        vector)."""
        if self._w(pid) == 0.0:
            return [None] * len(obs_imgs)
        u = np.asarray(patch.u_axis, np.float64)
        v = np.asarray(patch.v_axis, np.float64)
        center = self.positions[int(pid)]
        offsets: list[tuple[float, float] | None] = []
        for i in obs_imgs:
            d = self.centers[i] - center
            norm = float(np.linalg.norm(d))
            if norm < 1e-9:
                offsets.append(None)
                continue
            d = d / norm
            # Tile down (+y) maps to -v_axis (raster reverses v), so t projects
            # onto -v_axis to place the dot on the camera's side of the tile.
            s, t = float(d @ u), float(-(d @ v))
            r = float(np.hypot(s, t))
            if r > 1.0:  # numerical guard; |(s,t)| = sin(theta) <= 1 in exact math
                s, t = s / r, t / r
            offsets.append((s, t))
        return offsets
