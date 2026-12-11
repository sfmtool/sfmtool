# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
"""List the largest test-coverage gaps of a branch, from Codecov.

    python coverage_gaps.py                  # main: commit, files, areas, 0% files
    python coverage_gaps.py --top 30         # rank 30 files instead of 20
    python coverage_gaps.py --file PATH      # the uncovered line ranges of one file

The report is read from Codecov's public API, which needs no token for this
public repository. It is the report of the newest commit on the branch that
has all its uploads: Codecov shows a commit's report while the uploads are
still arriving, and a partial one reads whole crates as missing. A commit has
all its uploads when Codecov counts at least `--uploads` sessions for it. The
default is codecov.yml's `after_n_builds`, the uploads of every commit, plus
one on `main` for the `viewer` upload that a push to `main` adds.

The first line names the commit read, its time and its uploads; a `skipped`
line names each newer commit passed over as incomplete. Then come
tab-separated tables, each under a `# ` title: the files ranked by missed
lines, the areas (each crate's `src/`, each Python subpackage and
`src/sfmtool`'s own modules) with their totals, and the files at 0% with at
least `--min-lines` coverable lines.

A missed line is a line Codecov counts as a miss or a partial. Coverage is
`hits / lines`, in percent, over the lines Codecov counts as coverable.

`--file` prints the file's totals and its uncovered lines as ranges, where a
range runs on across lines that are not coverable (blank lines, comments) but
stops at a covered line.

When the API cannot be reached, answers with something other than a report,
or has no complete commit among the branch's newest 20, the script prints why
to stderr and exits with status 1, and prints no table.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.codecov.io/api/v2/github/sfmtool/repos/sfmtool"
CODECOV_YML = Path(__file__).resolve().parents[2] / "codecov.yml"
# How many of the branch's newest commits to look through for a complete one.
COMMITS_SEARCHED = 20

# Codecov's per-line codes in a file's `line_coverage`.
HIT, MISS, PARTIAL = 0, 1, 2


class CodecovError(Exception):
    pass


def fetch(url):
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise CodecovError(f"{url}: HTTP {e.code} {e.reason}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CodecovError(f"{url}: {e}") from e
    except ValueError as e:
        raise CodecovError(f"{url}: the answer is not JSON ({e})") from e


def default_uploads(branch):
    m = re.search(r"after_n_builds:\s*(\d+)", CODECOV_YML.read_text(encoding="utf-8"))
    if not m:
        raise CodecovError(f"{CODECOV_YML} sets no after_n_builds; pass --uploads")
    return int(m.group(1)) + (branch == "main")


def sessions(commit):
    return (commit.get("totals") or {}).get("sessions", 0)


def load(branch, uploads):
    """The newest commit on `branch` with `uploads` sessions, the newer
    commits passed over, and the commit's report."""
    query = urllib.parse.urlencode({"branch": branch, "page_size": COMMITS_SEARCHED})
    commits = fetch(f"{API}/commits/?{query}").get("results") or []
    skipped = []
    for commit in commits:
        if commit.get("state") == "complete" and sessions(commit) >= uploads:
            break
        skipped.append(commit)
    else:
        raise CodecovError(
            f"none of the {len(commits)} newest commits on {branch!r} has "
            f"{uploads} uploads"
        )
    sha = commit["commitid"]
    report = fetch(f"{API}/report/?sha={sha}")
    if not isinstance(report, dict) or not isinstance(report.get("files"), list):
        raise CodecovError(f"the report of {sha} has no file list")
    return commit, skipped, report


def missed(totals):
    return totals["misses"] + totals["partials"]


def percent(hits, lines):
    return f"{100.0 * hits / lines:.2f}" if lines else "-"


def area(name):
    parts = name.split("/")
    if parts[0] == "crates" and len(parts) > 2:
        return "/".join(parts[:3])
    if parts[:2] == ["src", "sfmtool"]:
        return "/".join(parts[:3]) if len(parts) > 3 else "src/sfmtool (own modules)"
    return "/".join(parts[:-1]) or name


def ranges(line_coverage):
    """The uncovered lines as "a-b" ranges, merged across uncoverable lines."""
    out = []
    start = end = None
    for line, code in sorted(line_coverage):
        if code == HIT:
            if start is not None:
                out.append((start, end))
                start = None
        elif start is None:
            start = end = line
        else:
            end = line
    if start is not None:
        out.append((start, end))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def row(totals, name):
    t = totals
    return f"{missed(t)}\t{t['lines']}\t{percent(t['hits'], t['lines'])}\t{name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--branch", default="main")
    parser.add_argument("--top", type=int, default=20, help="files to rank (20)")
    parser.add_argument(
        "--min-lines", type=int, default=20, help="least lines of a 0%% file (20)"
    )
    parser.add_argument(
        "--uploads",
        type=int,
        help="uploads of a complete commit (codecov.yml's after_n_builds, +1 on main)",
    )
    parser.add_argument("--file", help="print this file's uncovered line ranges")
    args = parser.parse_args()

    try:
        uploads = args.uploads or default_uploads(args.branch)
        commit, skipped, report = load(args.branch, uploads)
    except CodecovError as e:
        print(f"coverage_gaps: cannot read Codecov's report: {e}", file=sys.stderr)
        return 1

    files = report["files"]
    print(
        f"commit\t{commit['commitid']}\t{commit.get('timestamp', '-')}\t"
        f"{sessions(commit)} of {uploads} uploads\tbranch {args.branch}"
    )
    for c in skipped:
        print(
            f"skipped\t{c['commitid']}\t{c.get('timestamp', '-')}\t"
            f"{sessions(c)} of {uploads} uploads, not complete"
        )

    if args.file:
        found = [f for f in files if f["name"] == args.file]
        if not found:
            print(f"coverage_gaps: {args.file} is not in the report", file=sys.stderr)
            return 2
        f = found[0]
        print("missed\tlines\tcoverage\tfile")
        print(row(f["totals"], f["name"]))
        print(f"uncovered\t{ranges(f.get('line_coverage') or [])}")
        return 0

    t = report["totals"]
    print(
        f"total\t{t['lines']} lines\t{missed(t)} missed\t{percent(t['hits'], t['lines'])}%"
    )

    print(f"\n# files by missed lines (top {args.top} of {len(files)})")
    print("missed\tlines\tcoverage\tfile")
    ranked = sorted(files, key=lambda f: (-missed(f["totals"]), f["name"]))
    for f in ranked[: args.top]:
        print(row(f["totals"], f["name"]))

    areas = {}
    for f in files:
        a = areas.setdefault(
            area(f["name"]), {"lines": 0, "hits": 0, "misses": 0, "partials": 0}
        )
        for k in a:
            a[k] += f["totals"][k]
    print("\n# areas by missed lines")
    print("missed\tlines\tcoverage\tarea")
    for name, a in sorted(areas.items(), key=lambda a: (-missed(a[1]), a[0])):
        print(row(a, name))

    zero = [
        f
        for f in files
        if f["totals"]["hits"] == 0 and f["totals"]["lines"] >= args.min_lines
    ]
    print(f"\n# files at 0% with at least {args.min_lines} lines")
    print("lines\tfile")
    for f in sorted(zero, key=lambda f: (-f["totals"]["lines"], f["name"])):
        print(f"{f['totals']['lines']}\t{f['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
