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
the same tests uninstrumented on Windows and macOS. The viewer's coverage
comes from the `viewer-coverage` job, which runs `scripts/coverage.sh viewer`
(`sfm-explorer`'s lib tests and its windowed `ui_basic` suite, instrumented,
under Xvfb) on pushes to main only, since it takes about 20-35 min; pull
requests carry its coverage forward from main. CI also runs a fast
lint job (`ruff format --check`, `ruff check`, `cargo fmt --check`,
`cargo clippy -- -D warnings`) and a DCO check (see [Sign off your commits](#sign-off-your-commits-dco)).
The Linux pytest run is split into three shards that run side by side;
`SFMTOOL_TEST_SHARD=2/3 pixi run test` runs the second of them locally, and
with the variable unset every test runs.
CI does not build or test a draft pull request, and the required check `ci-ok`
fails on one; marking it ready for review starts the full run. Open a pull
request whose branch holds the commits of another open one as a draft, and mark
it ready once the other has merged and the branch is rebased onto `main`.
The lint job and the test jobs start together, so a formatting slip does not
stop the tests. When a run fails only because GitHub cancelled jobs it
never gave a runner, `.github/workflows/rerun-no-runner.yml` re-runs the
failed jobs, at most twice. On a pull request, though, the required check
`ci-ok` passes without the macOS jobs that never got a runner, and a run whose
`ci-ok` passed is not re-run. The run itself still shows as failed, and a
warning on `ci-ok` names the macOS jobs whose tests did not run; CI on main
runs them after the merge.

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
  camera adjustments and refined normals. Its scale is about 12.5% larger
  than v01's: the widest camera baseline, between images 01 and 17, is 5.77 m
  against v01's 5.13 m. v02's scale is the more likely to be right, but
  neither file is a precise metric reference, since both scales come from GPS
  distances to the bull and to farther objects rather than from measurements
  on the bull itself.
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
**frozen as a fixed starting point** for pipelines to work from. They are not
an attempt at a good result: each keeps the solve's defects, such as two-view
tracks with a narrow baseline and points off the surface, and no cleanup step
is applied to it. Each file is named for the solver and mode that made it:
`colmap_i` is `sfm solve --incremental` and `colmap_g` is `sfm solve --global`,
COLMAP's incremental and global mappers, both run through pycolmap. `subset`
says the file keeps part of the solve's points.

- `seoul_bull_sculpture/seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr`:
  all 17 images, 623 points and 1824 observations (57 KB).
- `dino_dog_toy/dino_dog_toy_colmap_i_solve_subset_v01.sfmr`: all 85 images,
  6626 points and 29961 observations (580 KB).
- `seattle_backyard/seattle_backyard_colmap_g_solve_subset_v01.sfmr`: all 26
  images, 966 points and 3971 observations (94 KB).

Each was solved in a copy of its directory, with the same
`.sfm-workspace.json`, by the pipeline its `scripts/init_dataset_*.sh` writes,
and then written with

```bash
sfm xform SOLVE.sfmr OUTPUT.sfmr \
  --camera-model SFMTOOL_PINHOLE \
  --to-embedded-patches \
  --prune-covered-observations \
  --select-points COUNT,min_per_image=80,order=random,seed=0 \
  --align-to GROUND_TRUTH.sfmr \
  --minimal wspath=.
```

with `seoul_bull_sculpture_ground_truth_v02.sfmr`,
`dino_dog_toy_ground_truth_v01.sfmr` and
`seattle_backyard_ground_truth_v01.sfmr` as the ground truths, and 600, 6500
and 900 as the counts. No step refines a point, a pose, the lens or a normal,
and the files hold no patch surface:

- `--camera-model SFMTOOL_PINHOLE` replaces the solve's `SIMPLE_RADIAL` camera
  with an `SFMTOOL_PINHOLE` one fitted to it over the observed angles, with a
  fit rms below 0.001 px. It moves no pose, point or keypoint and recomputes
  only the stored point errors. Unlike the ground truths of seoul_bull
  (`_v02`), dino and seattle_backyard, the files have no per-image camera
  adjustments.
- `--to-embedded-patches` gives each point a patch frame whose normal is the
  mean viewing direction, and keeps the SIFT detections as keypoints.
- `--prune-covered-observations` retires the observations that finer ones of
  other points cover in the same image, and drops the points left with fewer
  than two, at its defaults (a coarse observation is retired when a finer one
  lies anywhere inside its projected patch). It retired 1051 of 4009
  observations and dropped 322 of 1326 points on seoul_bull, 14165 of 85844
  and 2439 of 18418 on dino, and 3729 of 14356 and 701 of 3271 on
  seattle_backyard.
- `--select-points` keeps a random subset of the points left, with all their
  observations, and then tops up each image left with fewer than 80
  observations with further points it observes, until it has 80 or has none
  left. That adds 23, 126 and 66 points beyond the counts. In a later
  refinement with per-image camera adjustments, an image left thin takes its
  errors into its per-image adjustments instead of its pose. 80 lifts every
  thin image while the subset's error and track-length quantiles stay within
  about the spread they show between random seeds with no top-up. Every image
  keeps at least 80 observations, except seattle_backyard's last, which keeps
  all 69 it has after the prune.
- `--align-to` applies one similarity transform to the points, poses and
  normals, so the files are in their ground truth's frame and metres. The
  similarity is fitted by the points method of `sfm align`: each side's tracks
  are triangulated again through the other's cameras to find corresponding
  points, and a robust fit weighted by each point's uncertainty is made to
  them. Those triangulations only find the correspondences; the file's points
  move by the similarity alone.
- `--minimal` drops the thumbnails and the machine-local metadata.
- No `xform` step sets the unit, so each output was then loaded, given
  `clone_with_changes(world_space_unit="m")` and saved minimal again
  (`save(path, operation="xform", tool_options=..., minimal=True,
  workspace_path=".")`, with the step appended to the file's step list). That
  declares the metres the alignment put the file in, and changes nothing else.

The camera switch runs first so that it fits the lens over every observation.
The alignment runs on the subset, so it is fitted to the points the file
holds.

Read as they stand against the ground truth, with no further fit:

| | seoul_bull | dino | seattle_backyard |
|---|---|---|---|
| Point correspondences, inliers | 824, 803 | 7728, 7522 | 1222, 1222 |
| Weighted RMS, normalised RMS | 45 mm, 1.81 | 0.9 mm, 1.89 | 25 mm, 0.39 |
| Camera-centre error, median / max | 156 / 305 mm | 6 / 44 mm | 36 / 71 mm |
| Rotation error, median / max | 1.34° / 1.88° | 0.86° / 1.78° | 0.79° / 1.21° |
| Observation reprojection error, median | 0.30 px | 0.97 px | 0.22 px |
| The ground truth's | 0.10 px | 0.11 px | 0.06 px |

The points method fits the structure, weighting most the points triangulated
most tightly. On seoul_bull, the 12 points it shares with the ground truth
(by keypoints within 2 px in two images or more) that lie nearer their
nearest camera than the ground truth's median point does are a median of
46 mm from the ground truth's, while the cameras are further off. The
similarity fitted to the camera poses instead leaves the camera centres a
median of 66 mm off and those points 69 mm. `kerry_park` has no solve file.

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
pixi run gui -- test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr
pixi run gui -- test-data/images/dino_dog_toy/dino_dog_toy_colmap_i_solve_subset_v01.sfmr
pixi run gui -- test-data/images/seattle_backyard/seattle_backyard_colmap_g_solve_subset_v01.sfmr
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
