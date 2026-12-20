# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the two point fits on the test-data ground truths' tracks with
mismatches put in: the table and the cost in
specs/core/reconstruction/triangulation-rules.md § "The consensus fit".

Run from the repository root: ``pixi run python
scripts/consensus_point_fit_measurements.py``. The .sfmr files are read and
never written.

Each observation's pixel is first carried through its own image's intrinsics
to a ray and back through image 0's, so the one-camera binding reads every
observation through the lens that made it. A mismatch is the observation's
pixel replaced by a pixel drawn uniformly over that lens's frame.
"""

import time

import numpy as np

from sfmtool.reconstruction import (
    VERDICT_CODES,
    SfmrReconstruction,
    triangulate_points,
)

FILES = [
    "test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr",
    "test-data/images/dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr",
    "test-data/images/seattle_backyard/seattle_backyard_ground_truth_v01.sfmr",
    "test-data/images/kerry_park/kerry_park_ground_truth_v02.sfmr",
]
RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
BOUND_PX = 2.0
FINITE = [VERDICT_CODES["finite"], VERDICT_CODES["finite_pruned"]]


def rotation_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def load(path):
    """The ground truth's finite points with two or more observations, their
    observations' pixels through image 0's lens, and each point's mean distance
    from the cameras that see it."""
    r = SfmrReconstruction.load(path)
    xyzw = np.asarray(r.positions_xyzw, float)
    uv = np.asarray(r.keypoints_xy, float)
    oi = np.asarray(r.track_image_indexes, np.int64)
    op = np.asarray(r.track_point_indexes, np.int64)
    lens = r.image_intrinsics(0)
    common = np.full_like(uv, np.nan)
    for i in np.unique(oi):
        rows = np.nonzero(oi == i)[0]
        rays = r.image_intrinsics(int(i)).pixel_to_ray_batch(
            np.ascontiguousarray(uv[rows])
        )
        common[rows] = np.asarray(
            lens.ray_to_pixel_batch(np.ascontiguousarray(np.asarray(rays, float))),
            float,
        )
    keep = np.all(np.isfinite(common), axis=1) & (xyzw[op, 3] == 1.0)
    counts = np.bincount(op[keep], minlength=len(xyzw))
    points = np.nonzero((counts >= 2) & (xyzw[:, 3] == 1.0))[0]
    keep &= np.isin(op, points)
    remap = -np.ones(len(xyzw), np.int64)
    remap[points] = np.arange(len(points))
    q = np.asarray(r.quaternions_wxyz, float)
    t = np.asarray(r.translations, float)
    rot = np.array([rotation_matrix(x) for x in q])
    centres = -np.einsum("nji,nj->ni", rot, t)
    dist = np.linalg.norm(xyzw[op[keep], :3] - centres[oi[keep]], axis=1)
    slot = remap[op[keep]]
    return dict(
        name=path.split("/")[-1].split("_ground")[0],
        lens=lens,
        uv=common[keep],
        oi=oi[keep].astype(np.uint32),
        op=slot.astype(np.uint32),
        truth=xyzw[points, :3],
        depth=np.bincount(slot, weights=dist) / np.bincount(slot),
        q=q,
        t=t,
        rot=rot,
    )


def solve(d, uv, **fit):
    return triangulate_points(
        uv=uv,
        obs_image=d["oi"],
        obs_point=d["op"],
        camera=d["lens"],
        quaternions_wxyz=d["q"],
        translations=d["t"],
        n_points=len(d["truth"]),
        cheirality=True,
        prune_behind=True,
        **fit,
    )


def timed(d, uv, **fit):
    """The answer and the best of three times, in seconds."""
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        out = solve(d, uv, **fit)
        best = min(best, time.perf_counter() - start)
    return out, best


def residuals(d, xyz, uv):
    """Per observation, how far its pixel is from where its point projects."""
    local = np.einsum("nij,nj->ni", d["rot"][d["oi"]], xyz[d["op"]]) + d["t"][d["oi"]]
    px = np.asarray(d["lens"].ray_to_pixel_batch(np.ascontiguousarray(local)), float)
    r = np.linalg.norm(px - uv, axis=1)
    r[~np.isfinite(r)] = np.inf
    return r


def summary(d, out, uv, moved, clean):
    placed = np.isin(out["verdicts"], FINITE)
    rel = (np.linalg.norm(out["xyzw"][:, :3] - d["truth"], axis=1) / d["depth"])[placed]
    kept = ~out["disagreeing"] & ~out["pruned"] & placed[d["op"]]
    xyz = np.where(placed[:, None], out["xyzw"][:, :3], np.nan)
    named = out["disagreeing"]
    agreed = out["verdicts"][d["op"]] != VERDICT_CODES["no_consensus"]

    def share(mask):
        return f"{100 * named[mask].mean():.1f}%" if mask.any() else "n/a"

    return dict(
        placed=int(placed.sum()),
        no_consensus=out["census"]["no_consensus"],
        rel=f"{1e3 * np.median(rel):.2f}",
        worst=f"{rel.max():.2f}",
        residual=f"{np.median(residuals(d, xyz, uv)[kept]):.2f}",
        named_agreed=share(moved & agreed),
        named_all=share(moved),
        clean=f"{100 * named[clean].mean():.2f}%",
    )


def table():
    rng = np.random.default_rng(1234)
    for path in FILES:
        d = load(path)
        n = len(d["oi"])
        for rate in RATES:
            bad = rng.random(n) < rate
            uv = d["uv"].copy()
            uv[bad, 0] = rng.random(bad.sum()) * d["lens"].width
            uv[bad, 1] = rng.random(bad.sum()) * d["lens"].height
            moved = bad & (np.linalg.norm(uv - d["uv"], axis=1) > BOUND_PX)
            every, t_every = timed(d, uv)
            agreed, t_agreed = timed(d, uv, fit="consensus", consensus_px=BOUND_PX)
            e = summary(d, every, uv, moved, ~bad)
            c = summary(d, agreed, uv, moved, ~bad)
            print(
                f"| {d['name']} | {int(round(rate * 100))}% | {e['placed']} | {e['rel']} "
                f"| {e['worst']} | {e['residual']} | {c['placed']} | {c['no_consensus']} "
                f"| {c['rel']} | {c['worst']} | {c['residual']} | {c['named_agreed']} "
                f"| {c['named_all']} | {c['clean']} "
                f"| {1e3 * t_every:.0f} / {1e3 * t_agreed:.0f} |"
            )


def cost(repeat=20, rate=0.3):
    """Both fits over the dino ground truth's tracks `repeat` times over."""
    d = load(FILES[1])
    n = len(d["truth"])
    rng = np.random.default_rng(5)
    uv = np.tile(d["uv"], (repeat, 1))
    bad = rng.random(len(uv)) < rate
    uv[bad] = rng.random((bad.sum(), 2)) * [d["lens"].width, d["lens"].height]
    big = dict(d)
    big["oi"] = np.tile(d["oi"], repeat)
    big["op"] = np.concatenate([d["op"] + k * n for k in range(repeat)]).astype(
        np.uint32
    )
    big["truth"] = np.tile(d["truth"], (repeat, 1))
    lengths = np.bincount(big["op"])
    print(
        f"{len(big['truth'])} points, {len(uv)} observations, "
        f"{(lengths > 20).sum()} tracks longer than 20"
    )
    _, t_every = timed(big, uv)
    _, t_agreed = timed(big, uv, fit="consensus", consensus_px=BOUND_PX)
    print(f"every observation {t_every:.2f} s, consensus {t_agreed:.2f} s")


if __name__ == "__main__":
    table()
    cost()
