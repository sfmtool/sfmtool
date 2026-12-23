# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Record what ``grown_plane_normal`` does, phase by phase, for a few points.

For each point named, the track is built exactly as ``grown_plane_eval.py``
builds it (the point put on the bench at its ground-truth position, sightings
and half-extent, turned to the start's normal and fitted once), and
``grown_plane_normal`` is run with its detail phases recorded (through a
``sfmtool.progress.Progress(detailed=True)``) from each of two starts:

- ``mean_view``: the evaluation's start, the mean viewing direction;
- ``ground_truth``: the stored ground-truth normal (``--start ground_truth``
  in the evaluation).

    pixi run -e test python scripts/track_at_pixel/normal_sources/grown_plane_detail.py \\
        DATASET POINT [POINT ...] --out DIR [--label NAME] \\
        [--start mean_view|ground_truth ...] [--opt KEY=VALUE ...]

``DATASET`` is a name ``dataset.py`` knows (``seoul_bull``) or the path of a
ground-truth ``.sfmr``, as for ``grown_plane_eval.py``; ``prepare`` copies it
into its cache workspace. A ``POINT`` is a point index or a
``pt3d_<hash>_<index>`` id, whose hash must be the first eight hex digits of
the ``.sfmr``'s content hash. ``--opt KEY=VALUE``, repeated, passes a
keyword to ``grown_plane_normal``, as in the evaluation. ``--start``, repeated,
picks the starts (both by default).

Output goes to ``DIR/<start>/<label>/``, with ``<label>`` ``defaults`` when no
``--opt`` is given and otherwise the options joined (or ``--label``).
``point_<index>.json`` there is the evaluation's row for the point (its
``grown_*`` fields, the trace with each plane's error to the ground truth),
plus ``point_id``, ``start``, ``grown_options``, ``grown_phases`` (the step's
recorded phases, each a dict of ``name``, ``depth``, ``note``, ``start_s``,
``duration_s`` and ``messages``, a list of dicts of ``level`` and ``text``)
and ``grown_phase_ms`` (each phase name's summed ``ms`` and ``count``).

``DIR/cameras.json`` holds each image's name, pose and lens, as the evaluation
writes it. The step's sentence and its time per phase name (summed, slowest
first, each with its share of the step; a phase's time includes the phases
inside it) are printed for each point as it finishes, and at the end a table
for each start: the point, the errors of the start and of the step, the step's
outcome and the error of the plane it found, its weakest ``σ`` (every kept
estimate's information summed, and with each kept pair's halved) and
confidence, its views joined of those tried, the views it grew against the
reference of those beside the reference, the pairs kept of those matched, and
its wall time.

The 16 hand-picked points the grown-plane normal was designed on are
``dino_dog_toy`` (the candidate ground truth, given by its path)
``0 1 528 672 810 933``, ``seoul_bull`` ``120 50 236 32``, and ``kerry_park``
(``test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr``)
``85 200 228 342 91 242``.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from sfmtool.progress import Progress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from context import DatasetContext  # noqa: E402
from dataset import prepare  # noqa: E402
from grown_plane_eval import (  # noqa: E402
    add_step_argument,
    parse_option,
    run_grown,
    start_track,
    write_cameras,
)

POINT_ID = re.compile(r"^pt3d_([0-9a-fA-F]{8})_(\d+)$")
STARTS = ("mean_view", "ground_truth")


def parse_points(specs, recon):
    """Point indices from indices or ``pt3d_<hash>_<index>`` ids."""
    hash8 = recon.content_xxh128[:8].lower()
    points = []
    for spec in specs:
        match = POINT_ID.match(spec)
        if match:
            if match.group(1).lower() != hash8:
                raise SystemExit(
                    f"{spec} names a reconstruction with content hash "
                    f"{match.group(1)}, but this one's begins {hash8}"
                )
            index = int(match.group(2))
        elif spec.isdigit():
            index = int(spec)
        else:
            raise SystemExit(f"not a point index or pt3d_<hash>_<index> id: {spec!r}")
        if index >= recon.point_count:
            raise SystemExit(f"point {index} is past the {recon.point_count} points")
        points.append(index)
    return points, hash8


def run(ds, edited, p, start, grown_options):
    """The evaluation's row for ``p`` from ``start``, with the step's phases."""
    row, track, to_cam, gt = start_track(ds, edited, p, start=start)
    if track is None:
        return row
    progress = Progress(detailed=True)
    grown = run_grown(
        row, track, edited, ds, {**grown_options, "progress": progress}, to_cam, gt
    )
    if grown is not None:
        phases = [phase_dict(p) for p in progress.collected().phases()]
        row["grown_phases"] = phases
        row["grown_phase_ms"] = phase_breakdown(phases)
    return row


def phase_dict(phase):
    """A phase of the log as a dict, for the point's JSON."""
    return {
        "name": phase.name,
        "depth": phase.depth,
        "note": phase.note,
        "start_s": phase.start_s,
        "duration_s": phase.duration_s,
        "messages": [{"level": lv, "text": text} for lv, text in phase.messages],
    }


def phase_breakdown(phases):
    """Each phase name's summed time, ms, and how many times it ran.

    A phase's time includes the phases inside it, so the names do not add up
    to the step's.
    """
    out = {}
    for phase in phases:
        entry = out.setdefault(phase["name"], {"ms": 0.0, "count": 0})
        entry["ms"] += 1000 * phase["duration_s"]
        entry["count"] += 1
    return out


def breakdown_lines(breakdown):
    """The breakdown as lines, slowest first, each with its share of the step."""
    total = breakdown.get("grown plane normal", {}).get("ms", 0.0)
    lines = []
    for name, entry in sorted(breakdown.items(), key=lambda kv: -kv[1]["ms"]):
        share = 100 * entry["ms"] / total if total > 0 else float("nan")
        lines.append(
            f"    {name:<20s} {entry['ms']:9.1f} ms {share:5.1f}%  x{entry['count']}"
        )
    return lines


GROWN_HEADER = (
    " point  start  grown outcome  found  sigma  sig_b conf"
    " joined matched pairs       ms"
)


def grown_line(row):
    """One table line: the step on a point."""

    def deg(value):
        return "     -" if value is None else f"{value:6.2f}"

    confidence = {None: "-", True: "low", False: "ok"}[row.get("grown_low_confidence")]
    tried = row.get("grown_joined", 0) + row.get("grown_left_out", 0)
    pairs = row.get("grown_pairs", [])
    kept = sum(p["kept"] for p in pairs)
    return (
        f"{row['point']:6d} {deg(row.get('start_deg'))} {deg(row.get('grown_deg'))} "
        f"{row.get('grown_outcome', '-'):>7s} {deg(row.get('grown_found_deg'))} "
        f"{deg(row.get('grown_sigma_weak_deg'))} "
        f"{deg(row.get('grown_discounted_sigma_weak_deg'))} {confidence:>4s} "
        f"{row.get('grown_joined', 0):3d}/{tried:<3d} "
        f"{row.get('grown_matched', 0):3d}/{row.get('grown_candidates', 0):<3d} "
        f"{kept:2d}/{len(pairs):<2d} "
        f"{row.get('grown_ms', float('nan')):8.0f}"
    )


def main():
    # The step's sentence has a σ, which a Windows pipe's encoding lacks.
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("points", nargs="+", help="point indices or pt3d ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default=None, help="the options' directory name")
    ap.add_argument(
        "--start",
        action="append",
        choices=STARTS,
        default=None,
        help="a start to run from, repeated (both by default)",
    )
    add_step_argument(ap)
    args = ap.parse_args()
    grown_options = dict(parse_option(o) for o in args.opt)
    # As written, so a list keeps its commas and no brackets or spaces.
    label = args.label or (",".join(args.opt) or "defaults")
    from sfmtool.reconstruction import EditedReconstruction

    prepared = prepare(args.dataset, None, quiet=True)
    ds = DatasetContext(prepared)
    rec = ds.recon
    points, hash8 = parse_points(args.points, rec)
    for p in points:
        if ds.point_w[p] == 0 or len(ds.point_images[p]) < 2:
            raise SystemExit(
                f"point {p} is at infinity or seen in fewer than two images"
            )
    # One edited reconstruction for every point, as in the evaluation.
    edited = EditedReconstruction(rec)

    args.out.mkdir(parents=True, exist_ok=True)
    write_cameras(ds, prepared, args.out)
    for start in args.start or STARTS:
        directory = args.out / start / label
        directory.mkdir(parents=True, exist_ok=True)
        lines = []
        for p in points:
            row = run(ds, edited, p, start, grown_options)
            row["point_id"] = f"pt3d_{hash8}_{p}"
            row["start"] = start
            row["grown_options"] = grown_options
            with open(directory / f"point_{p}.json", "w") as sink:
                json.dump(row, sink, indent=1)
            text = row.get("grown_text") or row.get("grown_reason") or row["status"]
            print(f"{start} {label} {row['point_id']}: {text}", flush=True)
            for line in breakdown_lines(row.get("grown_phase_ms", {})):
                print(line, flush=True)
            if row["status"] == "ok":
                lines.append(grown_line(row))
        if lines:
            print(f"\n{prepared.name} from {start}, errors to the ground truth (deg)")
            print(GROWN_HEADER)
            print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
