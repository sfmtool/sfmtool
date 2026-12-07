# Contributing to sfmtool

Thanks for your interest in contributing! sfmtool is a personal project
aimed at making Structure from Motion (SfM) reconstruction fun to play
with. It is not a stable, supported tool — APIs, file formats, and CLI
shapes can all shift between commits — but if you have interesting
datasets sitting around, or you just want to poke at SfM, we hope you
enjoy trying it out.

Under the hood, sfmtool is a multi-language toolkit: a Python CLI and
pipeline (`src/sfmtool/`) on top of a Rust Cargo workspace (`crates/`).
The two are wired together by PyO3 bindings in `crates/sfmtool-py`.

sfmtool has been developed primarily with AI-assisted coding tools such
as [Claude Code](https://www.anthropic.com/claude-code). The `specs/`
directory is central to that workflow: features are designed in a spec
first, then implemented against it, and the specs are kept in sync as
behavior evolves. Before contributing, please get familiar with what's
there — see the [Specs](#specs) section below for the layout.

## Development environment

The project uses [Pixi](https://pixi.sh) for all environments and tasks.
Once Pixi is installed, run everything via `pixi run …`. If you'd rather
not prefix every command, `pixi shell -e test` (or another environment)
drops you into a subshell with that environment already activated, so
plain `pytest`, `cargo`, and `ruff` work directly.

```bash
pixi run sfm --help                 # Run the CLI
pixi run test                       # Python tests (pytest)
pixi run test -- tests/test_x.py    # Single test module
pixi run cargo test --workspace     # Full Rust test pass
pixi run test-rust                  # Rust tests with coverage
                                    # (excludes sfmtool-py + sfm-explorer)
pixi run coverage-all               # Combined Python + Rust coverage
pixi run gui                        # Launch the SfM Explorer GUI
```

Environments: `default`, `test`, `dev`, `cuda`. The CI matrix uses
`test`. See `pixi.toml` for the full task list.

The documentation site, <https://sfmtool.github.io/>, is built from its own
repository,
[sfmtool/sfmtool.github.io](https://github.com/sfmtool/sfmtool.github.io).
A change to a docs page, with its screenshots, goes in a PR there.

## Before you submit a PR

Run the checks that match what you changed.

| You changed…                          | Run                                             |
| ------------------------------------- | ----------------------------------------------- |
| Anything in `src/sfmtool/` or tests   | `pixi run fmt && pixi run check`                |
| Anything in `crates/`                 | `pixi run cargo fmt`, `pixi run cargo clippy --workspace --all-targets --features sfm-explorer/ui-tests -- -D warnings`, `pixi run cargo test --workspace` and `pixi run doc` |
| Anything re-exported via `sfmtool-py` | `pixi run maturin develop --release`, then the full `pixi run test` |
| Anything in `crates/sfm-explorer/`    | `pixi run -e ui ui-test` as well                |

The native extension `sfmtool._sfmtool` is **not** rebuilt by the editable
Python install — `maturin develop` is required after any Rust edit that
crosses the PyO3 boundary, otherwise Python tests run against a stale `.so`.

CI runs the instrumented coverage suite (`scripts/coverage.sh`) on Linux and
the same tests uninstrumented on Windows and macOS, plus a fast
lint job (`ruff format --check`, `ruff check`, `cargo fmt --check`,
`cargo clippy -- -D warnings`) and a DCO check (see [Sign off your commits](#sign-off-your-commits-dco)).
The lint job gates the test matrix, so a formatting slip won't burn the
full test budget.

## Specs

Design lives under `specs/` (subdirs: `cli/`, `core/`, `formats/`, `gui/`,
`workspace/`, `drafts/` for in-progress design drafts). For non-trivial
behavior changes, read the
relevant spec first and update it in the same PR. Not every CLI command
has a spec yet, and not every spec maps 1:1 to a top-level CLI command;
when in doubt, mention the gap in the PR description.

## Test data

Four datasets are checked in under `test-data/images/`:

- `seoul_bull_sculpture` — 17 @ 270×480 (the small fixture used in tests)
- `dino_dog_toy` — 85 @ 2040×1536
- `seattle_backyard` — 26 @ 360×640
- `kerry_park` — 24 rig frames × 2 fisheyes @ 480×480, with `kerry_park.camrig`

Bootstrap a workspace with `scripts/init_dataset_*.sh`. Reuse these in bug
reports and reproductions where possible.

All four datasets also carry reference reconstructions, in metres:

- `seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr` — all 17
  images; the scale comes from three GPS fixes.
- `seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr` — a newer
  version of the same 17 images, with an `SFMTOOL_PINHOLE` camera, per-image
  camera adjustments and refined normals.
- `kerry_park/kerry_park_ground_truth_v01.sfmr` — all 48 images, with the
  rig; the scale and orientation come from eight GPS fixes (X east, Y north).
- `kerry_park/kerry_park_ground_truth_v02.sfmr` — a newer version of the same
  48 images and rig, with two `SFMTOOL_FISHEYE` cameras that each have their
  own principal point, and refined normals; its camera positions match v01's
  to within 0.11 m, so it keeps v01's scale and orientation.
- `dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr` — all 85 images, with an
  `SFMTOOL_PINHOLE` camera, per-image camera adjustments and refined normals;
  the scale comes from four tape-measured distances between points on the toy.
- `seattle_backyard/seattle_backyard_ground_truth_v01.sfmr` — all 26 images,
  with an `SFMTOOL_PINHOLE` camera and per-image camera adjustments; the scale
  comes from three tape-measured distances, all on one fence panel in one
  corner of the scene, so it is less certain than the dino file's.

Three of them also carry the pipeline's own solve of the same images,
**deliberately uncorrected**, so that an evaluation also sees a reconstruction
that has not converged to the truth. Each is in the solve's own scale and axes,
not in metres, with a `SIMPLE_RADIAL` camera, and keeps a random subset of the
solve's points with all their observations:

- `seoul_bull_sculpture/seoul_bull_sculpture_solve_v01.sfmr` — all 17 images,
  600 of the solve's 1326 points (55 KB); incremental solve.
- `dino_dog_toy/dino_dog_toy_solve_v01.sfmr` — all 85 images, 6500 of 18418
  points (586 KB); incremental solve.
- `seattle_backyard/seattle_backyard_solve_v01.sfmr` — all 26 images, 850 of
  3271 points (86 KB); global solve.

Each was solved in a copy of its directory, with the same
`.sfm-workspace.json`, by the pipeline its `scripts/init_dataset_*.sh` writes,
and then written with

```bash
sfm xform SOLVE.sfmr DATASET_solve_v01.sfmr \
  --select-points COUNT,min_per_image=0,order=random,seed=0 \
  --to-embedded-patches --minimal wspath=.
```

which keeps the SIFT detections as keypoints and the mean viewing direction as
normals. Aligned to the ground truth (seoul_bull's `_v02`) by a similarity
transform, their camera centres are off by a median of 66 mm, 7 mm and 37 mm,
and their median reprojection error is 0.32, 0.97 and 0.26 px, where that of
the ground truths is 0.10, 0.11 and 0.06 px. `kerry_park` has no solve file.

The `_v01` suffix is a version, so a file name always means the same content:
a later correction, such as one found with SfM Explorer, goes into a new
version (`_v02`, …) rather than overwriting an earlier one, and a new solve of
a dataset is a new version of its solve file. The fixtures and scripts still
use the ground truths' `_v01` files; some Python and Rust tests of camera
models, per-image adjustments and the viewer read seoul_bull's `_v02`, a test
of the grown-plane normal reads the dino ground truth,
`tests/test_test_data_solves.py` checks that each solve file loads in place
with its counts, and no other test or script uses kerry_park's `_v02` or the
seattle_backyard ground truth.

Each directory has a `.sfm-workspace.json`, so the file opens in place:

```bash
pixi run gui -- test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr
pixi run gui -- test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr
pixi run gui -- test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr
pixi run gui -- test-data/images/kerry_park/kerry_park_ground_truth_v02.sfmr
pixi run gui -- test-data/images/dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr
pixi run gui -- test-data/images/seattle_backyard/seattle_backyard_ground_truth_v01.sfmr
pixi run gui -- test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_solve_v01.sfmr
pixi run gui -- test-data/images/dino_dog_toy/dino_dog_toy_solve_v01.sfmr
pixi run gui -- test-data/images/seattle_backyard/seattle_backyard_solve_v01.sfmr
```

They are minimal files with embedded patches and need no `.sift` files. The
test fixtures for `seoul_bull_sculpture` and `kerry_park` triangulate at the
reference poses rather than solving, so they build the same reconstruction
every time. Work in a bootstrapped workspace rather than running `sfm sift` or
a solve in any of these directories, which would write their output into
`test-data`.

## Commit style

Short, imperative subject lines (e.g. "Add a spec for the spherical tile
rig", "Fix NumPy to quaternion transpose bug"). Group related changes into
one commit; avoid noisy fixup commits in the final history.

## Sign off your commits (DCO)

This project uses the [Developer Certificate of Origin](https://developercertificate.org/).
Every commit must carry a `Signed-off-by` line certifying that you wrote
the change or otherwise have the right to submit it under the project's
license. Add it by committing with `-s`:

```bash
git commit -s -m "Your message"
```

This appends `Signed-off-by: Your Name <you@example.com>`, which must match
the commit author. CI enforces this on every PR; to fix existing commits:

```bash
git commit --amend -s            # the most recent commit
git rebase --signoff origin/main # every commit on the branch
```

## Reporting issues

Use the issue templates under `.github/ISSUE_TEMPLATE/`. Please include
the `pixi run sfm --version` output (or commit SHA) and the exact commands
you ran.
