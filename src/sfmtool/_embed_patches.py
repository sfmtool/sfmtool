# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end ``sift_files → embedded_patches`` orchestration.

:func:`embed_patches` runs the whole photometric pipeline (see
[the pipeline spec](../../specs/core/patch/sift-to-patch-reconstruction.md)): it
converts to the baseline embedded form, turns each point's patch to its
grown-plane normal, selects + vets the patch views per point, aligns every view's
keypoint to the point's reference render (with sub-pixel refinement), then hands the results to
:func:`sfmtool._patch_compaction.compact_to_embedded_patches` — the write tail
that culls under-supported points and renumbers the survivors into a valid
``embedded_patches`` :class:`SfmrReconstruction`. The ``sfm embed-patches`` CLI
is a thin wrapper over it.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

from sfmtool._patch_compaction import (
    compact_to_embedded_patches,
    reference_images_by_point,
    render_from_references,
    stored_reference_images,
    with_observation_readings,
)
from sfmtool._pose_math import recon_camera_centers
from sfmtool._sfmtool import ops
from sfmtool._sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool._sfmtool.patches import ImagePyramidSet, PatchCloud
from sfmtool.xform._filter_by_zncc_self_similarity_radius import (
    DEFAULT_MAX_ZNCC_SELF_SIMILARITY_RADIUS,
    points_passing_zncc_self_similarity_radius,
)
from sfmtool.xform._patch_params import _SAMPLERS

if TYPE_CHECKING:
    from sfmtool.progress import Phase, Progress


def _stage(progress: Progress | None, name: str) -> Phase | nullcontext[None]:
    """A phase ``name`` of ``progress`` to run one stage in, or a block that
    reports nothing when there is no ``progress``. Entered, it gives the
    ``Phase`` (or ``None``) to pass to the stage's kernel call."""
    return nullcontext() if progress is None else progress.phase(name)


def _refine_subpixel(
    cloud: PatchCloud,
    embedded: SfmrReconstruction,
    images: list[np.ndarray] | ImagePyramidSet,
    localizations: list[dict[str, Any]],
    *,
    refine: bool,
    resolution: int,
    sampler: str = "per_view",
    render_bitmaps: bool = False,
    progress: Any = None,
) -> tuple[list[dict[str, Any]], np.ndarray | None, np.ndarray | None]:
    """Run :meth:`PatchCloud.refine_keypoints` seeded at ``localizations``'s
    per-view keypoints, and splice the refined source-px keypoints back into the
    localizer's per-point dicts (preserving the kept-view membership, order, and
    every other field — only the per-view ``keypoints`` array is replaced).

    Per-point patch views and seeds are derived from the localizer's output so the
    refiner sees exactly the same membership the localizer chose; a point the
    localizer dropped (or never localized) keeps its localization dict unchanged.
    Each point's ``reference_image`` is passed on, so the refiner aligns the
    views to the same reference observation the localizer did and leaves its
    keypoint where it is. ``refine=False`` moves no keypoint (the input
    localizations are returned as is); combined with ``render_bitmaps`` it still
    runs the refiner **render-only** (``max_gn_steps=0``, seeds kept) so the
    bitmaps/validity below are produced at the localizer's own keypoints.

    Returns:
        ``(localizations, bitmaps, valid)``. Each refined localization dict
        carries ``reference_image``, the image of the reference observation the
        refiner aligned its views to (``None`` where there was none). With
        ``render_bitmaps=True``, ``bitmaps`` is a
        ``(point_count, R, R, 4)`` uint8 array of the stored bitmaps (each that
        reference's tile) at the FINAL per-view keypoints, scattered per
        source-point index (zero rows where no valid bitmap), and ``valid`` the
        parallel bool mask — the culled-point signal
        :func:`compact_to_embedded_patches` drops on, uniform for finite and
        infinity points. With ``render_bitmaps=False`` both are ``None``.
    """
    if not refine and not render_bitmaps:
        return localizations, None, None
    kwargs: dict[str, Any] = {}
    if not refine:
        # Render-only: keep every seed (no GN step) but still render the
        # stored bitmaps + validity at those seeds.
        kwargs["max_gn_steps"] = 0
    if render_bitmaps:
        kwargs["render_bitmaps"] = True

    # Build per-point patch views + patch keypoints parallel to each other (the
    # refiner reads `patch_keypoints[pid][k]` as the seed for the k'th view
    # of `patch_views[pid]`, in order — so the two MUST be built in the same loop).
    patch_views: dict[int, list[int]] = {}
    seeds: dict[int, list[list[float]]] = {}
    references: dict[int, int] = {}
    for loc in localizations:
        pid = int(loc["point_index"])
        views = np.asarray(loc["views"], dtype=np.uint32).tolist()
        kpts = np.asarray(loc["keypoints"], dtype=np.float64).reshape(-1, 2)
        if not views:
            continue
        patch_views[pid] = views
        seeds[pid] = [[float(p[0]), float(p[1])] for p in kpts]
        if loc.get("reference_image") is not None:
            references[pid] = int(loc["reference_image"])

    if not patch_views:
        # Nothing to refine (and nothing that could hold a bitmap).
        return localizations, None, None

    refined = cloud.refine_keypoints(
        embedded,
        images,
        patch_views=patch_views,
        patch_keypoints=seeds,
        point_indexes=list(patch_views.keys()),
        reference_images=references,
        resolution=resolution,
        sampler=sampler,
        progress=progress,
        **kwargs,
    )

    # Scatter the per-point stored bitmaps (rendered at the final keypoints) and
    # the parallel validity mask per SOURCE point index — zero rows / False where
    # the refiner produced no valid bitmap (the culled-point signal).
    bitmaps: np.ndarray | None = None
    valid: np.ndarray | None = None
    if render_bitmaps:
        n_points = embedded.point_count
        bitmaps = np.zeros((n_points, resolution, resolution, 4), dtype=np.uint8)
        valid = np.zeros(n_points, dtype=bool)
        for r in refined:
            bm = r.get("bitmap")
            if bm is not None:
                pid = int(r["point_index"])
                bitmaps[pid] = np.asarray(bm, dtype=np.uint8)
                valid[pid] = True

    # The refiner aligned each point's views to one reference observation,
    # whose tile its bitmap is; the localization dict carries its image
    # (``None`` where there is none) so the compaction can record which
    # observation it is.
    reference_by_pid: dict[int, int | None] = {
        int(r["point_index"]): r.get("reference_image") for r in refined
    }

    if not refine:
        # Render-only pass: the localizer's keypoints are used as is.
        localizations = [
            dict(loc, reference_image=reference_by_pid.get(int(loc["point_index"])))
            if int(loc["point_index"]) in reference_by_pid
            else loc
            for loc in localizations
        ]
        return localizations, bitmaps, valid

    # Splice the refined keypoints back into each point's localization dict.
    # The refiner returns views in input order and never changes membership
    # (the only drop is the projection gate — a view in which `project_i(X_p)`
    # fails to land in frame — which the localizer already filtered out). If
    # that *does* happen here (a different image was somehow rejected by the
    # refiner's gate), we fall back to the localizer's keypoint for any view
    # the refiner didn't return — preserving the compaction-side membership.
    refined_by_pid = {int(r["point_index"]): r for r in refined}
    out: list[dict[str, Any]] = []
    for loc in localizations:
        pid = int(loc["point_index"])
        r = refined_by_pid.get(pid)
        if r is None:
            out.append(loc)
            continue
        r_views = np.asarray(r["views"], dtype=np.uint32)
        r_kpts = np.asarray(r["keypoints"], dtype=np.float64).reshape(-1, 2)
        l_views = np.asarray(loc["views"], dtype=np.uint32)
        l_kpts = np.asarray(loc["keypoints"], dtype=np.float64).reshape(-1, 2)
        # Map refiner's per-view keypoints by image index, then walk the
        # localizer's view order to keep the membership identical.
        r_map = {int(v): r_kpts[i] for i, v in enumerate(r_views.tolist())}
        new_kpts = np.array(
            [r_map.get(int(v), l_kpts[i]) for i, v in enumerate(l_views.tolist())],
            dtype=np.float64,
        ).reshape(-1, 2)
        new_loc = dict(loc)
        new_loc["keypoints"] = new_kpts
        new_loc["reference_image"] = reference_by_pid.get(pid)
        out.append(new_loc)
    return out, bitmaps, valid


def _localizations_from_recon(recon: SfmrReconstruction) -> list[dict[str, Any]]:
    """Rebuild the per-point localization dicts (``point_index``, ``views``,
    ``keypoints``, ``reference_image``) from an ``embedded_patches`` recon's
    inline tracks and stored reference observations — the seed a later round's
    sub-pixel refinement starts from once the discrete localizer has run (round 1
    only), aligned to the same reference. Membership is exactly the recon's
    current track set."""
    references = stored_reference_images(recon)
    pt = np.asarray(recon.track_point_indexes)
    im = np.asarray(recon.track_image_indexes, dtype=np.uint32)
    kxy = np.asarray(recon.keypoints_xy, dtype=np.float64).reshape(-1, 2)
    by_pid: dict[int, dict[str, list]] = {}
    for k in range(len(pt)):
        d = by_pid.setdefault(int(pt[k]), {"views": [], "keypoints": []})
        d["views"].append(int(im[k]))
        d["keypoints"].append(kxy[k])
    return [
        {
            "point_index": pid,
            "views": np.asarray(d["views"], dtype=np.uint32),
            "keypoints": np.asarray(d["keypoints"], dtype=np.float64).reshape(-1, 2),
            "reference_image": (int(references[pid]) if references[pid] >= 0 else None),
        }
        for pid, d in sorted(by_pid.items())
    ]


def _keypoint_anchoring_enabled() -> bool:
    """Whether the photometric stages anchor a point's observed views on their
    **stored** keypoints rather than on the point's reprojection.

    A stored keypoint is the position an observation was actually matched at; the
    reprojection carries the point's residual, so sampling there measures the
    appearance shifted by that residual. The stages that already had a way to say
    so (the normal step, the sub-pixel refiner) have always been anchored; this
    switch covers the two that gained one later — view selection and the discrete
    localizer. ``SFMTOOL_EMBED_KEYPOINT_ANCHOR=0`` reverts both to projection
    anchoring.
    """
    return os.environ.get("SFMTOOL_EMBED_KEYPOINT_ANCHOR", "1") != "0"


def _stored_keypoints_by_image(
    recon: SfmrReconstruction,
) -> dict[int, dict[int, list[float]]]:
    """``point_index -> {image_index: [x, y]}`` from an ``embedded_patches``
    recon's inline observations — the stored keypoint each view was matched at.

    First observation wins where a point is observed twice in one image, matching
    the order-preserving dedup the kernels apply to a patch's views. A point (or a
    whole recon) with no inline keypoints simply contributes no entries, so every
    lookup misses and the caller falls back to the projection.
    """
    kxy = np.asarray(recon.keypoints_xy, dtype=np.float64).reshape(-1, 2)
    if len(kxy) == 0:
        return {}
    pt = np.asarray(recon.track_point_indexes)
    im = np.asarray(recon.track_image_indexes, dtype=np.uint32)
    out: dict[int, dict[int, list[float]]] = {}
    for k in range(len(pt)):
        out.setdefault(int(pt[k]), {}).setdefault(
            int(im[k]), [float(kxy[k, 0]), float(kxy[k, 1])]
        )
    return out


def _patch_normals(cloud: PatchCloud) -> np.ndarray:
    """Per-patch unit normal (``u × v``, normalized) for every patch, as an
    ``(N, 3)`` array — the quantity a normal step moves. Used only to report
    per-round normal evolution."""
    return np.asarray(
        [np.asarray(cloud[i].normal, np.float64) for i in range(len(cloud))]
    )


def _mean_angle_deg(n0: np.ndarray, n1: np.ndarray) -> float:
    """Mean angle (degrees) between corresponding rows of two ``(N, 3)`` unit-
    normal arrays."""
    if n0.size == 0:
        return 0.0
    dots = np.clip(np.sum(n0 * n1, axis=1), -1.0, 1.0)
    return float(np.degrees(np.arccos(dots)).mean())


def _grown_plane_normals(
    recon: SfmrReconstruction,
    pyramids: ImagePyramidSet,
    resolution: int,
    progress: Progress | None,
    label: str,
) -> PatchCloud:
    """Turn each finite point's patch of ``recon`` to its grown-plane normal
    (the op ``refine_all_normals`` at the patch resolution ``resolution``)
    and return the turned patch frames.

    ``recon`` stores no patch bitmaps, so ``resolution`` is the ``R`` the step
    works at: the working grid's side is chosen within ``R`` to ``2R`` and the
    closing render and reading are at ``R``.

    The plane is fitted over each point's track, every observation ``in``, at
    the keypoints ``recon`` stores; no keypoint moves. A point at infinity, and
    a point the step leaves unchanged or refuses, keeps its frame. Only the
    frames are taken from the refined value: its colours, reference
    observations and readings are not, since the later steps choose each
    point's reference, and the compaction and the final passes write the
    colours, bitmaps and readings the output stores.

    The step runs in a phase ``{label}: refining normals ({n} pts)`` of
    ``progress``, whose note says how many normals it turned, left unchanged
    and refused.
    """
    with _stage(
        progress, f"{label}: refining normals ({recon.point_count} pts)"
    ) as stage:
        done = ops.run(
            "refine_all_normals",
            EditedReconstruction(recon),
            {
                "normal": {
                    "op": "grown_plane_normal",
                    "params": {"resolution": resolution},
                }
            },
            images=pyramids,
            progress=stage,
        )
        report = done.values
        if stage is not None:
            agreement = report["mean_agreement"]
            agreement_text = "n/a" if agreement is None else f"{agreement:.2f}"
            stage.note(
                f"{label}: turned {report['turned']} of {report['read']} normals "
                f"(mean agreement {agreement_text}); left unchanged: "
                f"{report['none_joined'] + report['weak_turn']}, "
                f"refused: {report['kept']}"
            )
    return done.reconstruction.materialize()[0].patches


def _drop_grazing_observations(
    localizations: list[dict[str, Any]],
    cloud: PatchCloud,
    centers: np.ndarray,
    positions: np.ndarray,
    at_infinity: np.ndarray,
    max_obliquity_deg: float,
) -> tuple[list[dict[str, Any]], int]:
    """Drop observations whose view direction is more than ``max_obliquity_deg``
    off the surfel normal (``|v̂·n| < cos(max_obliquity_deg)``). A grazing view
    renders as a cross-view-consistent but degenerate smear that would otherwise
    bias the consensus and pull the normal toward grazing over subsequent rounds.
    Returns ``(pruned_localizations, n_dropped)``. ``90°`` is a no-op.

    ``at_infinity`` (bool per point index) flags points at infinity, which are
    left untouched: their ``positions`` row is a unit *direction*, not a location,
    so the ``centers - position`` view vector (and its obliquity) is meaningless —
    and the Rust normal refinement leaves their fixed tangent-sphere frame alone,
    so there is nothing to grade the view against."""
    if max_obliquity_deg >= 90.0:
        return localizations, 0
    cos_min = float(np.cos(np.radians(max_obliquity_deg)))
    pids = np.asarray(cloud.point_indexes)
    normals = {
        int(pids[i]): np.asarray(cloud[i].normal, np.float64) for i in range(len(cloud))
    }
    out: list[dict[str, Any]] = []
    dropped = 0
    for loc in localizations:
        pid = int(loc["point_index"])
        n = normals.get(pid)
        views = np.asarray(loc["views"], dtype=np.uint32)
        kpts = np.asarray(loc["keypoints"], dtype=np.float64).reshape(-1, 2)
        if n is None or len(views) == 0 or bool(at_infinity[pid]):
            out.append(loc)
            continue
        d = centers[views.astype(np.intp)] - positions[pid]
        nrm = np.linalg.norm(d, axis=1)
        valid = nrm > 1e-9
        cos = np.zeros(len(views))
        cos[valid] = np.abs((d[valid] / nrm[valid, None]) @ n)
        keep = valid & (cos >= cos_min)
        if keep.all():
            out.append(loc)
            continue
        dropped += int((~keep).sum())
        new_loc = dict(loc)
        new_loc["views"] = views[keep]
        new_loc["keypoints"] = kpts[keep]
        out.append(new_loc)
    return out, dropped


def _cull_by_zncc_self_similarity_radius(
    bitmaps: np.ndarray | None,
    localizations: list[dict[str, Any]],
    max_zncc_self_similarity_radius: float,
) -> tuple[list[dict[str, Any]], int]:
    """Drop from ``localizations`` the points whose stored bitmap slides over
    itself too far: those whose ZNCC self-similarity radius (**patch-grid px**)
    is over ``max_zncc_self_similarity_radius``. See
    ``specs/core/patch/zncc-self-similarity-radius.md``.

    The radius is read from each point's stored ``bitmaps`` (the reference
    view's render, scattered per source point) the overlap way, by the same
    pass rule the
    ``xform`` filter uses (``points_passing_zncc_self_similarity_radius``): at or
    below the bar passes, a ``NaN`` radius fails, and a point whose bitmap has
    no sample carrying data (no bitmap) has no reading and is kept. The radius
    is a property of the point's own bitmap, so removing a point here has no
    feedback on any survivor's bitmap, and the cull is safe to run early.
    Returns ``(kept_localizations, n_culled)``.
    """
    if bitmaps is None or not localizations:
        return localizations, 0
    passes, _ = points_passing_zncc_self_similarity_radius(
        bitmaps, max_zncc_self_similarity_radius
    )
    kept: list[dict[str, Any]] = []
    culled = 0
    for loc in localizations:
        pid = int(loc["point_index"])
        if pid < len(passes) and not passes[pid]:
            culled += 1
        else:
            kept.append(loc)
    return kept, culled


def _mean_keypoint_shift(
    recon: SfmrReconstruction,
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> float:
    """Mean per-observation keypoint displacement (source px) between two
    localization lists of ``recon``'s images, matched by ``(point_index,
    image_index)``, the shorter way round on a panorama."""
    cameras = recon.cameras
    # The width of each image that is a full panorama, whose x wraps there.
    periods = [
        cameras[int(c)].width if cameras[int(c)].model == "EQUIRECTANGULAR" else None
        for c in recon.camera_indexes
    ]
    after_by_pid = {int(loc["point_index"]): loc for loc in after}
    shifts: list[float] = []
    for lb in before:
        la = after_by_pid.get(int(lb["point_index"]))
        if la is None:
            continue
        b_views = np.asarray(lb["views"], dtype=np.uint32).tolist()
        b_kpts = np.asarray(lb["keypoints"], dtype=np.float64).reshape(-1, 2)
        a_views = np.asarray(la["views"], dtype=np.uint32).tolist()
        a_kpts = np.asarray(la["keypoints"], dtype=np.float64).reshape(-1, 2)
        a_map = {int(v): a_kpts[i] for i, v in enumerate(a_views)}
        for i, v in enumerate(b_views):
            a = a_map.get(int(v))
            if a is not None:
                dx, dy = a[0] - b_kpts[i, 0], a[1] - b_kpts[i, 1]
                if (period := periods[int(v)]) is not None:
                    dx -= period * np.round(dx / period)
                shifts.append(float(np.hypot(dx, dy)))
    return float(np.mean(shifts)) if shifts else 0.0


def embed_patches(
    recon: SfmrReconstruction,
    images: list[np.ndarray] | ImagePyramidSet,
    *,
    min_relative_zncc: float = 0.7,
    min_absolute_zncc: float = 0.5,
    max_member_zncc_self_similarity_radius: float = 2.5,
    patch_size: float = 15.0,
    max_shift_px: float = 3.0,
    min_views: int = 2,
    search: float = 6.0,
    resolution: int = 24,
    subpixel: bool = True,
    rounds: int = 2,
    max_obliquity_deg: float = 80.0,
    max_zncc_self_similarity_radius: float = DEFAULT_MAX_ZNCC_SELF_SIMILARITY_RADIUS,
    localize_search_strategy: str = "exhaustive",
    sampler: str = "per_view",
    progress: Progress | None = None,
) -> SfmrReconstruction:
    """Convert a ``sift_files`` reconstruction to ``embedded_patches``, running the
    full photometric pipeline (see
    ``specs/core/patch/sift-to-patch-reconstruction.md``).

    0. **Convert to the baseline ``embedded_patches`` form** with a single call to
       the Rust ``SfmrReconstruction.to_embedded_patches`` — the only step that
       reads the ``.sift`` files: it gives each point a mean-viewing ``(u, v)``
       frame, copies each observation's SIFT detection keypoint inline, and reads
       each image's hash from the ``.sift`` metadata. Everything below runs
       ``embedded_patches → embedded_patches``.
    1. **Refine each normal**: turn each finite point's patch to its
       grown-plane normal (the op ``refine_all_normals`` at ``resolution``,
       its other settings at their defaults), the one plane fitted over the
       point's track at the stored (SIFT) keypoints. No keypoint moves. A
       point at infinity, and a point the step leaves unchanged or refuses,
       keeps its frame.
    2. **Select the patch views** per point: the track plus other views that
       geometrically see the surfel and clear ``min_relative_zncc`` against a
       track-seeded template — the track views again rendered at their stored
       keypoints, both when fusing that template and when scoring against it.
    3. **Align** each view's keypoint to the point's reference render, then
       refine it to sub-pixel against the same reference, dropping views that
       won't co-register (grazing, out-of-frame, textureless in their own right,
       ``max_shift_px``, a low ZNCC against the reference absolutely or relative
       to their peers). The reference observation is the one an
       ``embedded_patches`` input stores for the point where it is in the view
       set, and otherwise the reference-view rule's pick at the starting
       keypoints; its keypoint is not moved, and later rounds keep it. The
       obliquity cut (``max_obliquity_deg``) runs before each round's
       sub-pixel pass and drops the reference like any other view; the
       sub-pixel pass's reference-view rule then picks again from the views
       left, and the output records that pick. Each
       observed view seeds at its stored keypoint; a view step 2 added has no
       observation, so it seeds at the point's projection.
       The final round's sub-pixel pass also renders each point's **stored
       bitmap** at the final keypoints: the tile of that reference
       observation, or none where there is no reference (points at
       infinity included — they render through the same ``w``-aware path),
       and reports per-point validity and the reference's image, which the
       output records as the point's reference observation. After the compaction, every
       point with a reference is rendered again from that observation through the stored
       ``f32`` keypoints and frame
       (:func:`~sfmtool._patch_compaction.render_from_references`), so dropping and
       adding the bitmaps gives the same bytes.
    4. **Cull + compact**: drop points left below ``min_views`` **and** points the
       sub-pixel pass produced no valid bitmap for (the culled-point
       signal, uniform for finite and infinity points), then renumber the
       survivors into a valid ``embedded_patches`` reconstruction carrying those
       bitmaps.

    Every photometric stage samples an observed view at the keypoint that
    observation was matched at rather than at the point's reprojection, so a
    point's residual never shifts the appearance being measured. Setting
    ``SFMTOOL_EMBED_KEYPOINT_ANCHOR=0`` reverts steps 2 and 3 to projection
    anchoring.

    Args:
        recon: A ``sift_files`` reconstruction (the caller validates this).
        images: The photographs, one per ``recon.image_names`` entry: an
            :class:`ImagePyramidSet` (``ImagePyramidSet.read(recon)``, as
            ``sfm embed-patches`` passes, which reads them through a
            photograph cache), or a list of full-resolution arrays matching
            each camera's dimensions (e.g. via ``read_image_rgb``), whose
            pyramids are built once here.
        patch_size: Surfel size — the full patch edge (feature-size multiples),
            halved to the library half-extent and passed to ``to_embedded_patches``.
            The ``15.0`` default is the size the other conversions use, and
            the one a review of grown-plane normals preferred; smaller
            patches give the refiners less texture (weaker normals, more
            self-similarity culls), larger ones keep fewer observations
            (see ``specs/cli/reconstruction/embed-patches-command.md``).
        min_relative_zncc, max_shift_px, min_views, search: The pipeline
            knobs documented in ``specs/cli/reconstruction/embed-patches-command.md``.
        min_absolute_zncc: Localizer gate — drop a view whose ZNCC against the
            reference render is finite and below this **absolute** floor.
            ``0`` disables it.
        max_member_zncc_self_similarity_radius: Localizer gate — drop a view
            whose **own** rendered tile fixes no 2D position: its ZNCC
            self-similarity radius is above this, in patch-grid px. A flat sky
            or water crop, or a lone straight edge, matches itself a few pixels
            away, so it is refused before it is scored. The radius reads at most ``3``,
            so ``3`` or more turns nothing out; ``0`` disables it. Default ``2.5``.
        resolution: The ``R × R`` patch grid the kernels render/score on, the
            normal step included.
        sampler: Pyramid sampler for view selection, the discrete localizer,
            the sub-pixel refiner and the stored bitmaps (the normal step uses
            the grown plane's own sampling): ``"per_view"`` (default: the sampler rule picks
            ``"anisotropic"`` or ``"bilinear_mip"`` for each view from its
            zoom), or one sampler for every view, ``"bilinear_mip"``,
            ``"bilinear"`` or ``"anisotropic"``.
        subpixel: Run the photometric sub-pixel keypoint refinement against
            the reference render in each round (default). ``False`` moves no
            keypoint after the localizer (the final round still runs a
            render-only pass to render the stored bitmaps + validity at those
            keypoints).
        rounds: Number of (normal-refinement, keypoint-refinement) rounds. Round 1
            fits the grown-plane normal at the SIFT keypoints, then runs the
            discrete localizer (the seed) and the sub-pixel keypoint refine. Each
            subsequent round fits every normal again over the point's current
            views (those view selection added included) at the *previous*
            round's keypoints, then
            re-refines the keypoints against the new normals — a fixed-point
            alternation. The per-point patch views can only shrink across rounds (the
            grazing-observation drop below); it is never expanded after round 1.
        max_obliquity_deg: After **each** round's normal refinement, before its
            sub-pixel pass, drop every observation viewing its surfel more than
            this off the (just-refined) normal (``< 90`` enables the filter),
            the reference observation included. Grazing views render as
            cross-view-consistent but degenerate smears; the low-parallax
            degeneracy tilts a normal toward grazing gradually across rounds, so a
            view only crosses the threshold once the tilt reaches it — pruning each
            round chases the tilt and culls a surfel that has gone fully edge-on
            rather than letting it settle into a smear.
        max_zncc_self_similarity_radius: Cull points whose round-1 stored
            bitmap can slide over itself further than this, in **patch-grid px**,
            **early** — right after round 1's localize + sub-pixel refine, before
            the multi-round refinement. The reading is the ZNCC self-similarity
            radius of the bitmap, read the overlap way, as the member gates read
            their tiles (see ``specs/core/patch/zncc-self-similarity-radius.md``): under 1
            for a corner or a texture, 3 for a straight edge or a flat patch, which
            the cross-view agreement gate lets through. At or below the bar
            passes; a point with no bitmap is kept. Enabling it forces the
            round-1 bitmap render. The default is the member gates' ``2.5``;
            ``3`` or more turns nothing out, and ``0`` (or a non-positive value)
            disables the cull.
        progress: A :class:`sfmtool.progress.Progress` that receives each
            stage as a phase, named as ``sfm embed-patches`` prints it (such
            as ``round 1/2: selecting views (99 pts)``), with the counts of
            the kernel the stage runs; the normal refinement's phase has a
            note saying how many normals it turned. Each round reports, as an
            info message, its mean normal change (deg) and mean keypoint
            shift (px), and the grazing observations it dropped and the
            points the self-similarity cull dropped where there are any.
            The round metrics are computed only when ``progress`` wants info
            messages. Cancelling it stops the run at its next kernel call
            with ``InterruptedError``.

    Returns:
        A new ``embedded_patches`` :class:`SfmrReconstruction`, ready to ``save()``.
    """
    # Fail before any pyramid is built: the sampler name is threaded into six
    # kernel calls, so an unknown one would otherwise surface deep in the run.
    # Shares the xform surfaces' tuple so the two can't drift.
    if sampler not in _SAMPLERS:
        raise ValueError(f"sampler must be one of {_SAMPLERS}, got {sampler!r}")
    # `subpixel` was a count of sub-pixel passes; it is now on or off.
    if not isinstance(subpixel, bool):
        raise ValueError(f"subpixel must be a bool, got {subpixel!r}")

    # The per-round metrics cost a pass over the patches, made only for a
    # Progress that keeps the messages they are reported in.
    report_rounds = progress is not None and progress.wants("info")
    half_extent = patch_size / 2.0
    cull_self_similar = max_zncc_self_similarity_radius > 0
    keypoint_anchor = _keypoint_anchoring_enabled()

    # Every kernel call below (six on a default two-round run) reads one
    # shared set. A list of arrays is cut into its pyramids once here, rather
    # than by each call.
    if isinstance(images, ImagePyramidSet):
        pyramids = images
    else:
        with _stage(progress, f"building image pyramids ({len(images)} imgs)"):
            pyramids = ImagePyramidSet(recon, images)

    # 0. The single `.sift`-consuming step: baseline embedded conversion. It sizes
    #    each point's mean-viewing frame by SIFT feature scale, copies the SIFT
    #    detection keypoints inline, and reads the image hashes from `.sift`
    #    metadata. Its frame, keypoints, and hashes are all consumed below. When
    #    the input is ALREADY embedded_patches (e.g. a cluster-bootstrap output
    #    with warp-derived surfel frames), there is no .sift to consume — its
    #    existing frames and keypoints are the baseline the refinement adapts.
    if recon.feature_source == "embedded_patches":
        embedded = recon
    else:
        with _stage(
            progress,
            f"round 1/{rounds}: converting sift→patches "
            f"({recon.point_count} pts, {len(images)} imgs)",
        ):
            embedded = recon.to_embedded_patches(
                normal="mean_viewing", extent="feature_size", extent_value=half_extent
            )

    # 1. Turn each finite point's patch to its grown-plane normal, fitted at
    #    the stored SIFT keypoints. (Stored bitmaps are NOT rendered here — the
    #    final round's sub-pixel pass renders them at the final keypoints,
    #    step 3.5.)
    if embedded.patches is None:
        raise ValueError("to_embedded_patches produced no patch frames to refine")
    n_before = _patch_normals(embedded.patches) if report_rounds else None
    cloud = _grown_plane_normals(
        embedded, pyramids, resolution, progress, f"round 1/{rounds}"
    )

    # 2. Expand + vet the patch views per point (round 1 only; membership is fixed
    #    afterwards).
    with _stage(
        progress, f"round 1/{rounds}: selecting views ({len(cloud)} pts)"
    ) as stage:
        selections = cloud.select_views(
            embedded,
            pyramids,
            min_relative_zncc=min_relative_zncc,
            resolution=resolution,
            sampler=sampler,
            # Fuse the reference — and score the track views against it — at the
            # keypoints those views were matched at, not at the point's
            # reprojection. Candidates have no observation, so they keep the
            # projection either way.
            keypoint_anchor=keypoint_anchor,
            progress=stage,
        )
    patch_views: dict[int, list[int]] = {
        int(s["point_index"]): np.asarray(s["admitted"]).tolist() for s in selections
    }

    # 3. Discrete localizer (the seed): seed each view's starting keypoint and
    #    align it to the point's reference render, dropping views that won't
    #    co-register. Runs once, in round 1. The reference is the observation
    #    an embedded_patches input stores for the point, where it is in the view
    #    set, and otherwise the reference-view rule's pick. An observed view seeds at
    #    its stored keypoint — the position it was matched at — and a view selection
    #    added seeds at the point's projection (it observes nothing, so it has no
    #    keypoint), which is the per-view `None` the binding takes.
    localize_seeds: dict[int, list[list[float] | None]] | None = None
    if keypoint_anchor:
        stored = _stored_keypoints_by_image(embedded)
        localize_seeds = {}
        for pid, views in patch_views.items():
            by_image = stored.get(pid)
            localize_seeds[pid] = (
                [None] * len(views)
                if by_image is None
                else [by_image.get(int(v)) for v in views]
            )
    with _stage(
        progress, f"round 1/{rounds}: localizing keypoints ({len(cloud)} pts)"
    ) as stage:
        localizations = cloud.localize_keypoints(
            embedded,
            pyramids,
            patch_views=patch_views,
            patch_keypoints=localize_seeds,
            reference_images=reference_images_by_point(embedded),
            search=search,
            max_shift_px=max_shift_px,
            min_relative_zncc=min_relative_zncc,
            min_absolute_zncc=min_absolute_zncc,
            max_member_zncc_self_similarity_radius=max_member_zncc_self_similarity_radius,
            resolution=resolution,
            search_strategy=localize_search_strategy,
            sampler=sampler,
            progress=stage,
        )

    # Drop grazing observations against the refined normal before the
    # sub-pixel pass, as every later round does, so the views it aligns (and
    # the bitmap it renders, the final one on a single-round run) are the ones
    # the output keeps, and the later rounds' consensus is not dragged toward
    # a degenerate grazing smear. The reference is cut like any other view:
    # a reference viewed more than `max_obliquity_deg` off the normal renders
    # as a smear, so the sub-pixel pass's reference-view rule picks again from
    # the remaining views, and that pick is recorded.
    localizations, n_dropped = _drop_grazing_observations(
        localizations,
        cloud,
        recon_camera_centers(embedded),
        np.asarray(embedded.positions, np.float64),
        np.asarray(embedded.point_is_at_infinity),
        max_obliquity_deg,
    )
    if report_rounds and n_dropped:
        progress.message(
            "info",
            f"dropped {n_dropped} grazing obs (> {max_obliquity_deg:.0f} deg off normal)",
        )

    # 3.5. Sub-pixel keypoint refinement, seeded at the localizer's kept keypoints
    #      (the localizer put each view in the basin; the LK refiner sharpens it)
    #      against the reference the localizer aligned them to. The FINAL
    #      round's pass also renders each point's stored bitmap (that reference's
    #      tile) at the final keypoints and reports per-point validity — the
    #      bitmaps and the culled-point drop signal the compaction consumes
    #      (with subpixel off the pass is render-only: seeds kept, bitmaps
    #      still rendered).
    seed_loc = localizations
    with _stage(
        progress, f"round 1/{rounds}: sub-pixel keypoint refine ({len(cloud)} pts)"
    ) as stage:
        # Round-1 bitmaps are needed for the final compaction on a
        # single-round run AND for the early self-similarity cull (below) on any
        # run; render them whenever either consumer is active.
        localizations, bitmaps, valid = _refine_subpixel(
            cloud,
            embedded,
            pyramids,
            localizations,
            refine=subpixel,
            resolution=resolution,
            sampler=sampler,
            render_bitmaps=rounds == 1 or cull_self_similar,
            progress=stage,
        )
    if report_rounds:
        ndeg = _mean_angle_deg(n_before, _patch_normals(cloud))
        kpx = _mean_keypoint_shift(recon, seed_loc, localizations)
        progress.message(
            "info",
            f"round 1/{rounds}: normal Δ {ndeg:.3f}°, keypoint Δ {kpx:.3f}px (vs seed)",
        )

    # Early self-similarity cull: drop points whose round-1 bitmap
    # slides over itself further than the bar, before the multi-round refinement
    # that dominates cost. The reading is per point and depends on nothing else,
    # so an early cull has no feedback on the survivors' bitmaps (unlike
    # view-dropping). Removing a point from `localizations` propagates cleanly
    # through the compaction renumbering, so culled points are absent from every
    # later round and the output.
    if cull_self_similar:
        localizations, n_culled = _cull_by_zncc_self_similarity_radius(
            bitmaps, localizations, max_zncc_self_similarity_radius
        )
        if report_rounds and n_culled:
            progress.message(
                "info",
                f"culled {n_culled} points whose bitmap slides over itself "
                f"(ZNCC self-similarity radius > "
                f"{max_zncc_self_similarity_radius:.2f} grid px)",
            )

    # Rounds 2..N: compact the current state into a self-contained embedded recon
    # (keeping every localized point, min_views=1), re-refine its normals against
    # the carried-forward keypoints, then re-refine the keypoints against the new
    # normals. Each iteration's (recon, cloud, localizations) are mutually
    # consistent in the compacted dense indexing.
    work_recon, work_cloud, work_loc = recon, cloud, localizations
    hashes = embedded.image_file_hashes
    for r in range(2, rounds + 1):
        # Intermediate recons carry no bitmaps — nothing reads them; the final
        # bitmaps are rendered by the last round's sub-pixel pass below.
        emb_r = compact_to_embedded_patches(
            work_recon, work_cloud, work_loc, hashes, min_views=1
        )
        n_before = _patch_normals(emb_r.patches) if report_rounds else None
        # Each point's track is now the views the localizer kept, the ones
        # view selection added included, so the plane is fitted over all of
        # them at the previous round's keypoints.
        cloud_r = _grown_plane_normals(
            emb_r, pyramids, resolution, progress, f"round {r}/{rounds}"
        )
        base_loc = _localizations_from_recon(emb_r)
        # Re-prune grazing observations against THIS round's refined normal: the
        # low-parallax degeneracy tilts a normal toward grazing gradually over
        # rounds, so a view that was near-frontal at round 1 only crosses the
        # threshold now. Pruning each round chases the tilt and culls a surfel that
        # has gone fully edge-on rather than letting it settle into a smear.
        base_loc, n_dropped = _drop_grazing_observations(
            base_loc,
            cloud_r,
            recon_camera_centers(emb_r),
            np.asarray(emb_r.positions, np.float64),
            np.asarray(emb_r.point_is_at_infinity),
            max_obliquity_deg,
        )
        with _stage(
            progress,
            f"round {r}/{rounds}: sub-pixel keypoint refine ({len(cloud_r)} pts)",
        ) as stage:
            loc_r, bitmaps, valid = _refine_subpixel(
                cloud_r,
                emb_r,
                pyramids,
                base_loc,
                refine=subpixel,
                resolution=resolution,
                sampler=sampler,
                render_bitmaps=r == rounds,
                progress=stage,
            )
        if report_rounds:
            ndeg = _mean_angle_deg(n_before, _patch_normals(cloud_r))
            kpx = _mean_keypoint_shift(recon, base_loc, loc_r)
            drop_note = f", dropped {n_dropped} grazing obs" if n_dropped else ""
            progress.message(
                "info",
                f"round {r}/{rounds}: normal Δ {ndeg:.3f}°, "
                f"keypoint Δ {kpx:.3f}px{drop_note}",
            )
        work_recon, work_cloud, work_loc = emb_r, cloud_r, loc_r
        hashes = emb_r.image_file_hashes

    # 4. Cull under-supported points (the real min_views) plus every point the
    #    final sub-pixel pass produced no valid bitmap for (finite and
    #    infinity alike), and compact into the final embedded_patches recon. The
    #    stored bitmaps are the final-keypoint reference-view tiles from that pass.
    #    Each point keeps the reference observation its views were aligned to
    #    (recorded at every compaction, so later rounds kept it). Every bitmap with a
    #    reference is then rendered again from the compacted value's stored
    #    (f32) keypoints and frames, so dropping and adding the bitmaps later
    #    gives the same bytes.
    with _stage(progress, "compacting survivors into embedded_patches"):
        result = compact_to_embedded_patches(
            work_recon,
            work_cloud,
            work_loc,
            hashes,
            patch_bitmaps=bitmaps,
            valid=valid,
            min_views=min_views,
        )
    if result.patch_bitmap_resolution is not None:
        with _stage(progress, "rendering bitmaps from the stored references"):
            final_bitmaps, references = render_from_references(
                result,
                pyramids,
                np.asarray(result.patch_bitmaps),
                np.asarray(result.reference_observations),
                resolution=resolution,
                sampler=sampler,
            )
            result = result.clone_with_changes(
                patch_bitmaps=final_bitmaps, reference_observations=references
            )
        # 5. Read every observation on its own render, against the bitmaps the
        #    file stores: the rows each observation's readings are kept in.
        with _stage(progress, "reading each observation on its render"):
            result = with_observation_readings(
                result, pyramids, resolution=resolution, sampler=sampler
            )
    return result
