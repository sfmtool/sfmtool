# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the tables of specs/core/bench/fill-surface-gaps-measurements.md.

    pixi run python scripts/fill_surface_gaps_measurements.py noise
    pixi run python scripts/fill_surface_gaps_measurements.py dino --work DIR

``noise`` prints the § "Keypoint noise" table: for each checked-in ground
truth with perspective cameras, its count of observations of finite points,
the per-axis keypoint noise read as the median reprojection error over
``sqrt(2 ln 2)``, and the reconstruction's ``reprojection_noise_px``. It
reads the files in place and writes nothing.

``dino`` prints the tables of § "The dino ground truth" and § "A second
run". It copies ``test-data/images/dino_dog_toy`` to ``DIR/dino_dog_toy``
(``DIR`` must be outside the repository, and an existing copy there is
reused), runs ``sfm xform --to-patch-surfaces --refine-normals`` on the
ground truth in that copy, then ``sfmtool.bench.fill_surface_gaps`` at its
defaults on the answer and again on the first run's answer. With
``--site-search-time`` it also times a run with ``keypoint_sigma_px=1e-6``,
which measures no fill-in, for § "Time". Build the extension from the tree
being measured first (``pixi run maturin develop --release``). The whole run
took about four minutes on 2026-12-16; the fill runs print their wall time.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sfmtool.bench import fill_surface_gaps
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction

REPO = Path(__file__).resolve().parent.parent
IMAGES = REPO / "test-data" / "images"

# The ground truths of the noise table, in its row order.
NOISE_GROUND_TRUTHS = (
    "dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr",
    "seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr",
    "seattle_backyard/seattle_backyard_ground_truth_v01.sfmr",
    "seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
)

# The median of the length of a 2D residual whose axes each have standard
# deviation sigma is sigma * sqrt(2 ln 2).
MEDIAN_OVER_SIGMA = math.sqrt(2.0 * math.log(2.0))


def observation_errors(recon: SfmrReconstruction) -> np.ndarray:
    """The reprojection error of every observation of a finite point."""
    finite = recon.positions_xyzw[:, 3] != 0.0
    track_points = recon.track_point_indexes
    errors = []
    for image in range(recon.image_count):
        rows = recon.compute_observation_reprojection_errors(image)
        # Column 0 is the observation's row in the track arrays for an
        # embedded_patches reconstruction, which every ground truth is.
        keep = finite[track_points[rows[:, 0].astype(np.int64)]]
        errors.append(rows[keep, 1])
    errors = np.concatenate(errors)
    return errors[np.isfinite(errors)]


def run_noise(_args: argparse.Namespace) -> None:
    print(
        "| Reconstruction | Observations | Per-axis sigma from the median, px "
        "| RMS noise, px |"
    )
    print("|---|---|---|---|")
    for rel in NOISE_GROUND_TRUTHS:
        recon = SfmrReconstruction.load(IMAGES / rel)
        errors = observation_errors(recon)
        sigma = float(np.median(errors)) / MEDIAN_OVER_SIGMA
        rms = recon.reprojection_noise_px()
        print(f"| `{Path(rel).name}` | {errors.size:,} | {sigma:.3f} | {rms:.3f} |")


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def fill(recon: SfmrReconstruction, **options) -> tuple[SfmrReconstruction, dict]:
    pyramids = ImagePyramidSet.read(recon)
    start = time.perf_counter()
    filled, report = fill_surface_gaps(recon, pyramids, **options)
    print(f"(fill_surface_gaps took {time.perf_counter() - start:.1f} s of wall time)")
    return filled, report


def print_first_run(report: dict) -> None:
    r = report["refusals"]
    d = report["drops"]
    print("| | |")
    print("|---|---|")
    print(f"| Candidate pairs | {report['candidate_pairs']:,} |")
    print(
        "| Refused: dissimilar size / too close / too few shared images / "
        f"too few edge texels | {r['dissimilar_size']} / {r['too_close']} / "
        f"{r['too_few_shared_images']} / {r['too_few_edge_texels']} |"
    )
    print(f"| Refused: depth edge / crease | {r['depth_edge']} / {r['crease']} |")
    print(
        f"| Refused: covered / next to a site | {r['covered']} / {r['next_to_site']} |"
    )
    print(f"| Sites | {len(report['sites']):,} |")
    print(f"| Fill-ins written | {report['accepted']:,} |")
    others = {
        k: v
        for k, v in d.items()
        if v and k not in ("too_few_views", "not_converged", "mask_too_small")
    }
    print(
        "| Dropped: too few views / not converged / mask too small | "
        f"{d['too_few_views']} / {d['not_converged']} / {d['mask_too_small']} |"
    )
    if others:
        print(f"| Dropped for other reasons | {others} |")
    print()

    fill_ins = [s for s in report["sites"] if s["outcome"] == "accepted"]
    sides = [a for s in fill_ins for a in s["agreement"] if a is not None]
    min_texels = min((a["texels"] for a in sides), default=0)
    both_sides = sum(all(a is not None for a in s["agreement"]) for s in fill_ins)
    print(
        f"{both_sides} of the {len(fill_ins)} fill-ins overlap both neighbours; "
        f"the fewest texels on a side is {min_texels}."
    )
    print()
    parallax = [abs(a["parallax_px"]) for a in sides]
    abs_z = [abs(a["z"]) for a in sides]
    over = [
        sum(a is not None and abs(a["z"]) > 3.0 for a in s["agreement"])
        for s in fill_ins
    ]
    print("| | |")
    print("|---|---|")
    print(
        f"| `\\|parallax_px\\|` over the {len(sides):,} sides, median / 90th "
        f"percentile | {percentile(parallax, 50):.3f} / "
        f"{percentile(parallax, 90):.3f} px |"
    )
    print(
        f"| `\\|z\\|`, median / 90th / 99th percentile / largest | "
        f"{percentile(abs_z, 50):.2f} / {percentile(abs_z, 90):.2f} / "
        f"{percentile(abs_z, 99):.2f} / {max(abs_z):.1f} |"
    )
    share_over = 100.0 * sum(z > 3.0 for z in abs_z) / len(abs_z)
    print(f"| Sides over `\\|z\\| = 3` | {share_over:.1f}% |")
    print(
        "| Fill-ins within `\\|z\\| ≤ 3` of both neighbours / over on one side "
        f"/ on both | {over.count(0)} / {over.count(1)} / {over.count(2)} |"
    )
    views = [s["views"] for s in fill_ins]
    added = [s["added_by_search"] for s in fill_ins]
    print(
        f"| Observations per fill-in, median | {percentile(views, 50):.0f}, "
        f"{percentile(added, 50):.0f} of them added by the geometry search |"
    )
    moved = [s["moved_half_extents"] for s in fill_ins]
    print(
        "| Centre's distance from its placed position, median / 90th "
        f"percentile | {percentile(moved, 50):.3f} / {percentile(moved, 90):.3f} "
        "half-extents |"
    )
    included = [s["included_share"] for s in fill_ins]
    print(f"| Share of texels included, median | {percentile(included, 50):.2f} |")
    print()
    worst = sorted(fill_ins, key=lambda s: -(s["worst_abs_z"] or 0.0))[:5]
    print("The fill-ins with the largest |z| on a side:")
    for s in worst:
        zs = [None if a is None else round(a["z"], 1) for a in s["agreement"]]
        px = [None if a is None else round(a["parallax_px"], 2) for a in s["agreement"]]
        print(f"  between {s['neighbours']}: z {zs}, parallax_px {px}")
    print()


def print_second_run(first: dict, second: dict, input_points: int) -> None:
    first_filled = {
        tuple(s["neighbours"]) for s in first["sites"] if s["outcome"] == "accepted"
    }
    first_dropped = {
        tuple(s["neighbours"]) for s in first["sites"] if s["outcome"] != "accepted"
    }
    sites = second["sites"]
    again = [s for s in sites if tuple(s["neighbours"]) in first_dropped]
    again_written = sum(s["outcome"] == "accepted" for s in again)
    again_few_views = sum(s["outcome"] == "too_few_views" for s in again)
    kinds = [0, 0, 0]  # input/fill-in, two fill-ins, two inputs
    for s in sites:
        if s["outcome"] != "accepted":
            continue
        fill_ins = sum(p >= input_points for p in s["neighbours"])
        kinds[{1: 0, 2: 1, 0: 2}[fill_ins]] += 1
    print("| | |")
    print("|---|---|")
    print(f"| Candidate pairs | {second['candidate_pairs']:,} |")
    print(f"| Refused as covered | {second['refusals']['covered']:,} |")
    print(f"| Sites | {len(sites):,} |")
    refilled = sum(tuple(s["neighbours"]) in first_filled for s in sites)
    print(
        "| Sites of the first run among them, of its "
        f"{len(first_filled)} filled | {refilled} |"
    )
    print(
        f"| Sites the first run dropped, tried again, of its {len(first_dropped)} "
        f"| {len(again)}, of which {again_written} written and "
        f"{len(again) - again_written} dropped again ({again_few_views} for too "
        "few views) |"
    )
    print(f"| Fill-ins written | {second['accepted']:,} |")
    print(
        "| Between an input patch and a fill-in / two fill-ins / two input "
        f"patches | {kinds[0]} / {kinds[1]} / {kinds[2]} |"
    )
    agreeing = sum(
        s["outcome"] == "accepted"
        and all(a is None or abs(a["z"]) <= 3.0 for a in s["agreement"])
        for s in sites
    )
    print(f"| Fill-ins within `\\|z\\| ≤ 3` of both neighbours | {agreeing} |")


def run_dino(args: argparse.Namespace) -> None:
    work = args.work.resolve()
    if work == REPO or REPO in work.parents:
        sys.exit(f"--work must be outside the repository: {work}")
    copy = work / "dino_dog_toy"
    if not copy.exists():
        shutil.copytree(IMAGES / "dino_dog_toy", copy)
    gt = copy / "dino_dog_toy_ground_truth_v01.sfmr"
    surfaces = copy / "dino_gt_surf.sfmr"
    if not surfaces.exists():
        subprocess.run(
            [
                "sfm",
                "xform",
                str(gt),
                str(surfaces),
                "--to-patch-surfaces",
                "--refine-normals",
            ],
            check=True,
        )
    recon = SfmrReconstruction.load(surfaces)
    status = recon.patch_surface_status
    measured = int(np.count_nonzero(status)) if status is not None else 0
    print(
        f"{recon.point_count:,} points, {measured:,} of them with a measured "
        "patch surface."
    )
    print()

    if args.site_search_time:
        print("Site search alone (keypoint_sigma_px = 1e-6):")
        fill(recon, keypoint_sigma_px=1e-6)
        print()

    print("## The dino ground truth")
    filled, first = fill(recon)
    print_first_run(first)

    print(f"## A second run, on the {filled.point_count:,} points of the first")
    _, second = fill(filled)
    print_second_run(first, second, filled.point_count - first["accepted"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="table", required=True)
    sub.add_parser("noise", help="the keypoint noise table")
    dino = sub.add_parser("dino", help="the dino ground truth's run tables")
    dino.add_argument(
        "--work",
        type=Path,
        required=True,
        help="a directory outside the repository for the copy",
    )
    dino.add_argument(
        "--site-search-time",
        action="store_true",
        help="also time a run that measures no fill-in",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"noise": run_noise, "dino": run_dino}[args.table](args)


if __name__ == "__main__":
    main()
