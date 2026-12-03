# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Patch-strip rendering and weighted-NCC photoconsistency scoring.

Pure helpers for the ``compare --strips`` engine: a Gaussian patch window,
weighted normalized cross-correlation between two patches, and rendering a
point's per-view patches into a single horizontal strip annotated with each
view's image index. This is a Python, per-pair scorer: it scores a pair of
reconstructions' renders of one point against each other, where the Rust patch
kernels score the views of a single reconstruction's points.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def gauss_window(patch: int) -> np.ndarray:
    """Flattened Gaussian weighting (sigma = patch/4) over a ``patch``x``patch`` tile."""
    u = np.arange(patch) - patch / 2 + 0.5
    gx, gy = np.meshgrid(u, u)
    sig = patch / 4.0
    return np.exp(-(gx**2 + gy**2) / (2 * sig**2)).ravel()


def _wncc(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    sw = w.sum()
    da = a - (w * a).sum() / sw
    db = b - (w * b).sum() / sw
    den = np.sqrt((w * da * da).sum() * (w * db * db).sum())
    return float((w * da * db).sum() / den) if den > 1e-9 else 0.0


def masked_wncc(
    a: np.ndarray,
    b: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    w: np.ndarray,
) -> float:
    """Weighted NCC of two tiles over the samples both carry image data at,
    each weighted by ``w``, the mean over the colour channels of a colour tile.

    A sample either tile has no image data at (``valid_a`` / ``valid_b``
    ``False``: an excluded texel, one the view does not see, or one off the
    photograph) takes no part, so its black colour never enters the score.
    ``nan`` when the tiles share no such sample; ``0.0`` when either has no
    contrast over them."""
    weight = w * (valid_a.ravel() & valid_b.ravel())
    if not weight.sum() > 0.0:
        return float("nan")
    if a.ndim == 2:
        return _wncc(a, b, weight)
    return float(
        np.mean([_wncc(a[..., c], b[..., c], weight) for c in range(a.shape[-1])])
    )


def render_track_strip(
    obs_imgs: list[int],
    patch_of: Callable[[int], tuple[np.ndarray, np.ndarray]],
    w: np.ndarray,
    *,
    tile: int,
    inner: tuple[int, int] | None = None,
    sep: int = 2,
    reproj_errs: list[float] | None = None,
    per_view_scores: bool = False,
    normal_offsets: list[tuple[float, float] | None] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Render a point's observations as a horizontal RGB patch strip, returning
    ``(strip, mean_pairwise_ncc, n_views)``. Tiles are labeled by image index;
    ``obs_imgs`` is expected pre-sorted by the caller. ``patch_of`` returns a
    view's tile and the mask of its samples that carry image data; each pair of
    views is scored over the samples both carry data at (``masked_wncc``), and
    the strip's score is the mean over the pairs that share one, ``nan`` when
    none does.

    With ``inner = (offset, size)`` (context mode) each patch is rendered larger
    than the validated extent; NCC is scored on the central ``size`` sub-patch
    and a 1px box is drawn around it, so the surrounding scene context is visible
    while the score still reflects the point's own surfel.

    With ``per_view_scores`` each tile is additionally labeled (bottom-left) with
    that observation's NCC against the other views (the mean of its pairwise
    scores), and, when ``reproj_errs`` is given (parallel to ``obs_imgs``), its
    reprojection error in pixels.

    With ``normal_offsets`` (parallel to ``obs_imgs``, each an ``(s, t)`` in the
    patch tangent frame or ``None``) each tile gets an obliquity marker: a line
    from the patch-extent centre (fronto-parallel, i.e. viewing straight down the
    surface normal) to a dot at ``(s, t)`` mapped onto the patch-extent box. The
    dot reaches the box edge as the view grazes the surface (90 deg off the
    normal), so its displacement shows how oblique — and thus how distortion-prone
    — that view of the surfel is, and in which in-plane direction the camera lies.
    """
    obs = obs_imgs
    rendered = [patch_of(i) for i in obs]
    patches = [p for p, _ in rendered]
    masks = [m for _, m in rendered]
    if inner is not None:
        off, sz = inner
        cores = [p[off : off + sz, off : off + sz] for p in patches]
        core_masks = [m[off : off + sz, off : off + sz] for m in masks]
    else:
        cores, core_masks = patches, masks
    n = len(cores)
    # Symmetric pairwise NCC matrix; the mean of all pairs is the strip score, and
    # each view's mean over the others is its per-view (leave-one-out) score.
    pair = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(a + 1, n):
            pair[a, b] = pair[b, a] = masked_wncc(
                cores[a], cores[b], core_masks[a], core_masks[b], w
            )

    def _mean(values: np.ndarray) -> float:
        defined = values[~np.isnan(values)]
        return float(defined.mean()) if defined.size else float("nan")

    mean_ncc = _mean(pair[np.triu_indices(n, k=1)])
    per_view = [_mean(pair[k]) for k in range(n)] if per_view_scores else None

    tiles = []
    for k, (img_idx, pf) in enumerate(zip(obs, patches)):
        p8 = np.clip(pf, 0, 255).astype(np.uint8)
        src_sz = p8.shape[0]
        p8 = cv2.resize(p8, (tile, tile), interpolation=cv2.INTER_NEAREST)
        # Patches arrive RGB, as the source images are read, and the montage is
        # RGB, so a colour tile is annotated as it is and a grey one is
        # expanded to three channels.
        rgb = p8 if p8.ndim == 3 else cv2.cvtColor(p8, cv2.COLOR_GRAY2RGB)
        if inner is not None:
            off, sz = inner
            scale = tile / src_sz
            x0, x1 = round(off * scale), round((off + sz) * scale)
            cv2.rectangle(rgb, (x0, x0), (x1 - 1, x1 - 1), (0, 255, 0), 1)
        if normal_offsets is not None and normal_offsets[k] is not None:
            # Obliquity marker: box centre = fronto-parallel; the dot at (s, t)
            # (patch tangent frame, |(s,t)| <= 1) drifts to the box edge as the
            # view grazes. Box maps [-1, 1] to the patch-extent box (the green box
            # in context mode, else the whole tile).
            s, t = normal_offsets[k]
            if inner is not None:
                off, sz = inner
                scale = tile / src_sz
                bx0, bx1 = round(off * scale), round((off + sz) * scale)
            else:
                bx0, bx1 = 0, tile
            bc = 0.5 * (bx0 + bx1)
            bh = 0.5 * (bx1 - bx0)
            dx, dy = round(bc + s * bh), round(bc + t * bh)
            c0 = round(bc)
            cv2.line(rgb, (c0, c0), (dx, dy), (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(
                rgb, (dx, dy), max(2, tile // 36), (255, 0, 255), -1, cv2.LINE_AA
            )
            cv2.circle(rgb, (c0, c0), 1, (255, 255, 255), -1)
        cv2.putText(
            rgb,
            str(img_idx),
            (2, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (255, 255, 0),  # yellow
            1,
            cv2.LINE_AA,
        )
        if per_view is not None:
            cv2.putText(
                rgb,
                f"n{per_view[k]:+.2f}",
                (2, tile - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (255, 255, 0),  # yellow
                1,
                cv2.LINE_AA,
            )
            if reproj_errs is not None:
                cv2.putText(
                    rgb,
                    f"e{reproj_errs[k]:.1f}",
                    (2, tile - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (255, 255, 0),  # yellow
                    1,
                    cv2.LINE_AA,
                )
        tiles.append(rgb)

    sep_col = np.full((tile, sep, 3), 40, np.uint8)
    row: list[np.ndarray] = []
    for t in tiles:
        row.extend((t, sep_col))
    return np.hstack(row[:-1]), mean_ncc, len(obs)
