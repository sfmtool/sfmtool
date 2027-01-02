# Working in the sfmtool Repository

Multi-language SfM toolkit: a Python CLI and pipeline orchestration layer
(`src/sfmtool/`) on top of a Rust Cargo workspace (`crates/`) that owns the
algorithms, file-format I/O, GUI viewer, and PyO3 bindings. Config lives in
`pyproject.toml` and `pixi.toml`.

## Environments and tasks

This repo uses [Pixi](https://pixi.sh). Run everything via `pixi run …`.
Environments: `default` (runtime), `test` (adds pytest, ruff, maturin,
cargo-llvm-cov), `dev` (ipython), `cuda` (CUDA-enabled
pycolmap). `test-ci` is `test` minus the editable `sfmtool` self-install, so
`pixi install` does no Rust build — CI uses it and compiles the extension once
via `maturin develop --release`; locally prefer `test` (imports work with no
extra step). See `pixi.toml` for the full task list.

```bash
pixi run test                       # Python tests (pytest)
pixi run test -- tests/test_xxx.py  # Single test module
pixi run test-rust                  # Rust tests w/ coverage (excludes sfmtool-py + sfm-explorer)
pixi run coverage-all               # Combined Python + Rust coverage (scripts/coverage.sh)
pixi run fmt && pixi run check      # Python format + lint (ruff)
pixi run cargo {fmt,clippy,test,check} --workspace
pixi run doc                        # Rustdoc gate (warnings are errors)
pixi run maturin develop --release  # Rebuild PyO3 bindings after Rust edits
pixi run gui [-- path.sfmr]         # Build and run the SfM Explorer (release)
pixi run gui-mcp [path.sfmr]        # …with its MCP endpoint, for an agent to drive
pixi run sfm …                      # Run the CLI
```

### Task completion checks

When finishing a task, run the checks for what you changed. Choose them by
what the change touches, not by which test files you edited, and before a push
run them in full on the last commit:

- Python changes → `pixi run fmt && pixi run check` and the relevant tests
- Rust changes → `pixi run cargo fmt`, `pixi run cargo clippy --workspace
  --all-targets --features sfm-explorer/ui-tests -- -D warnings`,
  `pixi run cargo test --workspace` and `pixi run doc`
- Changes under `crates/sfmtool-py/` or to anything re-exported through it →
  `pixi run maturin develop --release` (the `.so` does **not** rebuild
  automatically despite the editable Python install), then the full
  `pixi run test`: `tests/test_module_layout.py` and the
  `test_*_registration.py` modules check invariants across files
- Changes to `sfm-explorer` (anything the viewer draws, any MCP tool) →
  `pixi run -e ui ui-test` too, since `ui_basic` lists every entry of some
  menus. On Windows its real-mouse test fails with "could not aim at the
  viewer's own window" when the desktop is locked; report that test as not
  run, not as a pass. That failure alone does not block a push or a PR, since
  CI's `ui-test-windows` job runs it, but the rest of `ui_basic` must pass.

### Quality standards

Every change is held to [`specs/STANDARDS.md`](specs/STANDARDS.md); read it
before making or reviewing one. In short: points at infinity (`w = 0` rows) are
supported; a function that can run longer than about a second takes a
`&Progress`, with no `foo` / `foo_with_progress` pair; input to a binding or a
library crate's public API never panics (it returns an error, which a binding
raises as a Python exception); logic lives in Rust, with no Python wrapper that
repeats what a binding does; medians and quantiles use `sfmtool_core::numeric`;
every file format has the same I/O shape in `sfmtool.fileio`, validated in its
format crate; a file format's version changes, and an old version stops
being read, as `specs/formats/format-versions.md` says; an `sfm-explorer`
item is private or `pub(crate)` unless the crate's public interface exports
it, which the `unreachable_pub` lint checks
for every item but struct fields; a viewer gesture follows the interaction
rules G1–G13 in `specs/gui/interaction-rules.md`, which a panel's spec cites
rather than restates; a convention has no documented exceptions; a
test asserts something that can fail; a test takes only the time its
assertions need, made faster by a cheaper input or shared work, never by
dropping a case or an assertion; a test writes only under a temporary
directory of its own (`tempfile::TempDir` or `tmp_path`), never a fixed path
under the system temporary directory. If code breaks a standard, fix the
code; fix a spec or doc only where the code is right.

The standards on names, layout and builds are the easiest to miss while
editing:

- A leading `_` marks a Python name internal, and code outside `src/sfmtool/`
  imports only public names.
- `import sfmtool` and `sfm --help` load no Python submodule and no command
  module: a new public name from a Python submodule goes in `_LAZY_NAMES` and
  the `if TYPE_CHECKING:` imports in `sfmtool/__init__.py`, and a new command
  is a row in `cli.COMMANDS`, its help the first sentence of its docstring.
- A Rust module with submodules is `foo.rs` beside `foo/`: no change adds a
  `foo/mod.rs`, and a change that restructures a module converts its `mod.rs`
  ([STANDARDS.md](specs/STANDARDS.md#a-rust-module-with-submodules-is-a-file-beside-its-directory));
  a settings struct is `*Options` (`specs/GLOSSARY.md` § "Rust type names").
- Every `.rs` file under `crates/` and `.py` file under `src/`, `tests/` and
  `scripts/` opens with the two-line `Copyright The SfM Tool Authors` /
  `SPDX-License-Identifier: Apache-2.0` header
  ([STANDARDS.md](specs/STANDARDS.md#every-source-file-carries-the-license-header)).
- Rustdoc builds without warnings: a doc link from a public item to a private
  one is a plain code span, not a reason to widen the item's visibility.
- The workspace builds at its MSRV, and the viewer without its `mcp`
  feature, so an item that only the MCP code uses is gated on `mcp`.

### Implementing a change

Whenever you implement a change in this repository — a bug fix, a feature or
one step of one, a spec or doc correction, a refactor — use the
`implement-change` skill (`skills/implement-change/SKILL.md`). It has an
implementer agent make the change and an independent auditor agent check it,
repeating until the auditor finds nothing that needs rework. Other skills that
implement changes, such as `fix-report-findings`, call it for each change. The
implementer and auditor agents that skill launches are the exception: they do
the work directly and do not invoke it again.

### Opening a pull request

**Every PR body follows `.github/PULL_REQUEST_TEMPLATE.md`** — read it before
writing the description, not after. Its sections (Summary / Changes / Testing
/ Screenshots and Renders / Checklist / License) are what reviewers look for,
and `gh pr create --body` bypasses the template silently: GitHub only
prefills it in the web editor, so a PR opened from the CLI gets whatever body
you hand it and no warning that a template existed. Keep the checklist items and the
License block verbatim, ticking what applies and marking the rest `n/a` with
the reason, rather than deleting the lines.

**Open a stacked pull request as a draft** (`gh pr create --draft`). A pull
request is stacked when its branch holds the commits of another open pull
request. CI does not build or test a draft: a full run takes more than three
hours of runner time, the runners are shared by every open pull request and
`main`, and the result is out of date once the branch is rebased. The required
check `ci-ok` fails on a draft because its tests did not run, so that failure
needs no fix. For a stack:

- Name the pull requests to merge first in the Summary: "**Merge after #N**".
- When the last of them has merged, rebase only this pull request's own commits,
  with `git rebase --onto <upstream>/main <last commit of the branch below>`,
  since the merge squashed the commits of that branch. Resolve every conflict:
  GitHub runs no CI on a pull request that conflicts with `main`. Push with
  `--force-with-lease`, remove the "Merge after" line, and then run `gh pr ready`
  with this pull request's own number, which starts CI.
- If `ci-ok` still says that the pull request is a draft after that, GitHub took
  the push after the change to ready. Run `gh pr ready --undo` and `gh pr ready`
  again.
- Do this only for the next pull request of the stack. Leave the ones above it
  drafts, and do not rebase and mark a whole stack ready at once.

A pull request that is not stacked is opened ready for review.

**A visible change needs screenshots or renders in the PR**, in its
"Screenshots and Renders" section. That is any change to what the viewer
draws (a menu entry, a label, a tooltip, a panel, a layout, a colour, the 3D
view's rendering), to a docs page, or to an image the code renders or writes:
the output image of a CLI command, or the output of a helper or library
function that renders or encodes an image (a renderer, a texture, a thumbnail
or patch bitmap builder, an image encoder). Show a before/after pair when
something that already existed changed. No visible change is too small to
need them: a new menu entry or a renamed label counts. When no CLI command
writes a library renderer's images, render them with a throwaway program or
a test that is not committed, and host them as screenshots are hosted. Give
each rendered image a caption saying what was rendered with which options. Write
`n/a` only when nothing visible and no rendered image changes, and say what
was checked ("n/a: Rust core only, no viewer, docs or rendered image
change"). `skills/implement-change/SKILL.md` § "Screenshots and renders" says
how to take them on copies of `test-data`, crop out local paths and
usernames, and host them on the fork.

**The docs site is in another repository.** Its pages, their screenshots and
its build live in
[sfmtool/sfmtool.github.io](https://github.com/sfmtool/sfmtool.github.io),
usually checked out beside this one as `../sfmtool.github.io`, and are served at
<https://sfmtool.github.io/>. The site describes the released version of
sfmtool. When a change here alters what a docs page should say or show, open no
PR there for it: the site is updated for the release that contains the change.
A correction to a page that is wrong about the released version, with its
screenshots, goes in a PR to that repository, not to this one.

### Writing style

Specs, doc comments, commit messages and PR descriptions are written in plain
language. Do not use mannered prose: no metaphors or idioms where a
straightforward literal phrase says the same thing clearly. Write "the
constellation query matched no other image", not "the constellation came up
empty-handed". Name the thing and say what it does.

## Structure at a glance

- `src/sfmtool/` — the Python package. Entry point is `cli.py`
  (Click + `_cli_group.CategoryGroup` for categorized `--help`). Subpackages:
  - `_commands/` — one module per top-level CLI subcommand, imported only when
    its command runs (a row in `cli.COMMANDS`; see below)
  - `align/` — alignment of multiple reconstructions (pairwise, by-cameras, by-points, multi-way)
  - `analyze/` — reconstruction analysis: summary, per-image metrics, depth, covisibility/frustum graphs
  - `camera/` — camera intrinsics, EXIF/config-based inference, `camera_config.json` resolution
  - `camrig/` — `.camrig` rig construction, copy, pattern matching, solve resolution
  - `colmap/` — COLMAP interop: DB setup for the solvers, binary/pycolmap ↔ `.sfmr` conversion, DB export
  - `feature_match/` — descriptor matching, polar/rectified sweep, flow matching, geometric filtering
  - `merge/` — merge aligned reconstructions (point correspondences + pose refinement)
  - `motion/` — camera-motion discontinuity analysis (image sequences + reconstructions)
  - `rig/` — multi-sensor rig ingestion/rendering: the `rig_config.json` format `sfm camrig cp` converts, frame grouping, insv2rig/pano2rig, equirect render
  - `sift/` — SIFT feature extraction (COLMAP, OpenCV, and `sfmtool` Rust
    backends) and `.sift` path helpers; the file I/O itself is
    `sfmtool.fileio`'s `SiftFile`, `write_sift` and `SiftWriteQueue`
  - `strips/` — patch-strip montages behind `compare --strips` and
    `inspect --strips` (surfel strip rendering, NCC scoring, montage layout)
  - `xform/` — reconstruction transforms (align, filter, rotate, scale, translate, bundle-adjust, …)
  - `visualization/` — colormap, heatmap, discontinuity display
- `crates/` — Cargo workspace, 15 crates:
  - `sfmtool-progress` — the `Progress` parameter a long call reports its
    phases, messages, counts and fraction through and is cancelled by. Its own
    crate, std-only, so the format crates report through the same type
    `sfmtool-core` does; core re-exports it as `sfmtool_core::progress`
  - `sfmtool-params` — the schema of a settings struct (each field's wire
    name, doc comment, field type, default, unit and range), its conversion
    to and from a JSON value and its range checks, read by the `Params`
    derive, and the property sheet model a form of the settings is drawn
    from; also the `Values` derive a report's schema comes from, and the op
    choice field type. Depends only on `std` and `serde_json`, so any crate can
    describe its settings with it (`specs/params.md`)
  - `sfmtool-params-derive` — the proc-macro crate of `#[derive(Params)]`
    and `#[derive(Values)]`, which `sfmtool-params` re-exports
  - `sfmtool-sift-format`, `sfmtool-matches-format`, `sfmtool-sfmr-format`,
    `sfmtool-camrig-format`, `sfmtool-kdf-format` — on-disk formats (all ZIP + zstd)
  - `sfmtool-archive-io` — the ZIP + zstd container primitives those five share
    (entry read/write, XXH128 section hashing), and the `workspace` metadata
    object with the rule a reader finds that workspace by; each format crate
    keeps its own schema, validation and error type
  - `sfmtool-sfmr-patch-format` — the `.sfmr-patch.json` patch file: one
    point's patch from a reconstruction, as readable JSON rather than an
    archive
  - `sfmtool-colmap` — COLMAP binary + SQLite interop
  - `sfmtool-core` — algorithms: camera, alignment, distortion, epipolar, matching, frustum, optical flow, transforms, spatial indexing
  - `sfmtool-ops` — operations defined once: each op's params, ports and
    values, the type-erased `DynOp` a surface calls, and the registry of ops
    and op families; so far the two bench normal steps, Refine All
    Normals, Expand All Track Views, Prune Covered Observations, Resect
    Image, Convert to Patch Surfaces, Drop Patch Surfaces, Drop Colour Model, Fill Surface
    Gaps, Build Patch Cover, Calibrate Colour Model and Calibrate Images Not
    Calibrated. Above core. All but the normal steps run from Python through code that names no
    op, `sfmtool.ops.run`, which gives the op the workspace's cache, and the
    first three of those from `sfm xform` through
    `OpTransform` (Convert to Patch Surfaces, the two drops, Fill Surface Gaps
    and the two calibrations have `sfm xform` options with transforms of their
    own, and Build Patch Cover has none). In the viewer and MCP the eleven run through
    `start_op`, which names no op either, and the normal steps through code of
    their own. Each op that `sfmtool.ops.run` runs is also a function of
    `sfmtool.ops` named by its id, made from the registry when the extension
    loads (`specs/ops.md`)
  - `sfm-explorer` — native GUI viewer (winit + wgpu + egui); window title
    "SfM Explorer", or "SfM Explorer - <file>.sfmr" once a file is loaded
  - `sfmtool-py` — PyO3 bindings, compiled as `sfmtool._sfmtool`; also carries
    the viewer entry point `run_explorer`, which `sfm explorer` calls in its
    own process
- `tests/` — pytest (top-level modules + `tests/camrig/`, `tests/matching/`,
  `tests/patch/`, `tests/rig/`, `tests/rust_bindings/`, `tests/sift/` and
  `tests/xform/`). Fixtures in
  `conftest.py` — notably `isolated_seoul_bull_image` and
  `isolated_seoul_bull_17_images`. `tests/camrig/`, `tests/patch/` and
  `tests/xform/` each add a
  `conftest.py` of shared helpers, imported as `from .conftest import …`
  (the other subpackages have none). Look for `test_*_rust_bindings.py` modules
  that exercise the PyO3 surface. `tests/rust_bindings/` holds one subpackage
  per `sfmtool._sfmtool` submodule (`analysis/`, `bench/`, `geometry/`, …),
  with that submodule's `test_*_registration.py` where it has one (`patches`
  shares `reconstruction/test_reconstruction_patches_registration.py`); a test that
  spans several submodules goes under the one its main subject is registered
  in, and the cross-cutting `test_fortran_order_bindings.py` stays at the top.
- `specs/` — design specs, indexed by `specs/README.md`. Read the relevant file
  before making non-trivial changes and update it when behavior diverges.
  **`specs/GLOSSARY.md` holds the words this project has settled on** -- read it
  before naming a function, a wire tool, a field or a user-facing string, and
  add to it when a naming question is settled by argument. A glossary entry
  outranks a count of which spelling is currently more common in the tree. Each
  area carries a `README.md` index — `cli/` (all commands, by category), each
  `core/` module subdir, `formats/`, `gui/`, `workspace/`. Add a row there when
  you add a spec. **Start a new spec from `specs/TEMPLATE.md`**, whose default
  order is: purpose, then the public Rust interface *with why it is shaped that
  way and an example call*, then the theory, then implementation notes — and
  those notes carry what the code cannot (a cross-function invariant, why this
  loop order, a numerical hazard), never a transcription of the body. It is a
  starting point, not a form: drop, merge or reorder sections where the subject
  is served better. What holds regardless is that the opening paragraph reads for
  someone who has read no other spec, that a caller can find out what to call
  without wading through a derivation, and that a spec describes what the code
  **is**, in the present tense — write a change proposal in `specs/drafts/` and
  convert it before filing, so no standing spec says "new module X" or "prior
  state (before this change)". Location encodes lifecycle, so a standing spec
  carries no `**Status:**` line and opens with its purpose paragraph; only a
  draft in `specs/drafts/` opens with `**Status:** Draft`. A specified-but-unbuilt
  part is a present-tense sentence in the standing spec plus an amendment draft it
  links both ways, never an inline "not yet implemented" marker. The pointer at
  the implementing code belongs in the spec's interface section, with repo paths
  written as relative Markdown links. The `audit-specs` skill audits a sample of specs
  against the template on each run, for those invariants rather than for
  conformance. Subdirs mirror the code they describe:
  - `cli/` — one file per command, grouped by the `--help` category the command
    is registered under in `cli.py` (`workspace/`, `image-feature/`,
    `reconstruction/`, `visualization/`, `automation/`,
    `image-processing/`, `colmap-interop/`, and `other/` for `sfm version`);
    the `xform` sub-commands nest in `cli/reconstruction/xform/`
  - `core/` — algorithm design, one subdir per `sfmtool-core` module
    (`analysis/`, `camera/`, `features/`, `geometry/`, `patch/`,
    `reconstruction/`, `spherical/`, `workspace/`)
  - `formats/` — on-disk formats, one per format crate
  - `gui/` — `sfm-explorer` design, flat
  - `workspace/` — workspace layout and its config files
- `test-data/images/` — four checked-in datasets:
  `seoul_bull_sculpture` (17 @ 270×480), `dino_dog_toy` (85 @ 2040×1536),
  `seattle_backyard` (26 @ 360×640), `kerry_park` (24 rig frames × 2 fisheyes
  @ 480×480, with `kerry_park.camrig`). Bootstrap with `scripts/init_dataset_*.sh`.
  `seoul_bull_sculpture` also holds
  `seoul_bull_sculpture_ground_truth_v01.sfmr`, a reference reconstruction of
  its 17 images, in metres. A
  `.sfm-workspace.json` beside the images makes that directory its workspace,
  so it opens in place (`pixi run gui --
  test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr`).
  It is a minimal file with embedded patches, so it needs no `.sift` files; its
  scale comes from three GPS fixes. Beside it is
  `seoul_bull_sculpture_ground_truth_v02.sfmr`, a newer version of the same
  17 images, also minimal and in metres: an `SFMTOOL_PINHOLE` camera with a
  radial B-spline and per-image focal, principal-point, B-spline and
  rolling-shutter adjustments, and refined normals. The two differ in scale by
  about 12.5%: the widest camera baseline, between images 01 and 17, is
  5.13 m in v01 and 5.77 m in v02. v02's is the more likely to be right, but
  neither is a precise metric reference, since both scales come from GPS
  distances to the bull and to farther objects rather than from measurements
  on the bull itself. `kerry_park` likewise holds
  `kerry_park_ground_truth_v01.sfmr`, all 48 images with the rig, in metres
  with X east and Y north from eight GPS fixes, and its own marker. Beside it
  is `kerry_park_ground_truth_v02.sfmr`, a newer version of the same 48 images
  and rig, also minimal and in metres: two `SFMTOOL_FISHEYE` cameras, each with
  its own principal point and a radial B-spline, and refined normals. Its camera
  positions match v01's to within 0.11 m, so it keeps v01's scale and axes.
  `dino_dog_toy` holds `dino_dog_toy_ground_truth_v01.sfmr`, all 85 images,
  minimal and in metres, with an `SFMTOOL_PINHOLE` camera, per-image camera
  adjustments and refined normals; its scale comes from four tape-measured
  distances between points on the toy. Its marker caps SIFT at 2500 features,
  as `scripts/init_dataset_dino_dog_toy.sh` does, so its `feature_prefix_dir`
  differs from seoul_bull's and kerry_park's. `seattle_backyard` holds
  `seattle_backyard_ground_truth_v01.sfmr`, all 26 images, minimal and in
  metres, with an `SFMTOOL_PINHOLE` camera and per-image camera adjustments;
  its scale comes from three tape-measured distances, all on one fence panel
  in one corner of the scene, so it is less certain than dino's. Its marker
  caps SIFT at 2000 features, as `scripts/init_dataset_seattle_backyard.sh`
  does, so its `feature_prefix_dir` differs from those of the other three.
  Beside its ground truths, each of `seoul_bull_sculpture`, `dino_dog_toy`
  and `seattle_backyard` holds a solve file,
  `seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr`,
  `dino_dog_toy_colmap_i_solve_subset_v01.sfmr` and
  `seattle_backyard_colmap_g_solve_subset_v01.sfmr`: the pipeline's own solve
  of the same images, **frozen as a fixed starting point** for pipelines to
  work from. It is not an attempt at a good result: it keeps the solve's
  defects, such as two-view tracks with a narrow baseline and points off the
  surface, and no cleanup step is applied to it. The name gives the solver
  and mode, `colmap_i` for `sfm solve --incremental` and `colmap_g` for `sfm
  solve --global`, COLMAP's incremental and global mappers through pycolmap,
  and `subset` says it keeps part of the solve's points. Each was solved in a
  copy of the directory with the same marker, by the dataset's
  `scripts/init_dataset_*.sh` pipeline (`sfm sift --extract`, `sfm match
  --cluster`, `sfm match --derive-pairs`, then `sfm solve --seed 42`), and
  written by `sfm xform SOLVE OUT --camera-model SFMTOOL_PINHOLE
  --to-embedded-patches --prune-covered-observations --select-points
  COUNT,min_per_image=80,order=random,seed=0 --align-to GT.sfmr --minimal
  wspath=.`, with seoul_bull's `_v02` as its GT. No step refines a point,
  pose, lens or normal: `--camera-model` fits an `SFMTOOL_PINHOLE` camera,
  with no per-image adjustment, to the solve's `SIMPLE_RADIAL` one and
  recomputes only the stored errors; `--to-embedded-patches` sets each normal
  to the mean viewing direction and keeps the SIFT detections as keypoints;
  `--prune-covered-observations` and `--select-points` only remove
  observations and points, the subset keeping at least 80 observations in
  each image, or all an image has; `--align-to` applies one similarity,
  fitted by the points method to the subset's tracks triangulated again
  through the GT's cameras, so the files are in the GT's frame and metres;
  and `--minimal` drops the thumbnails. The `xform` output was then loaded and saved minimal
  again through `clone_with_changes(world_space_unit="m")`, which declares
  the metres and changes nothing else. The prune runs at its defaults. The
  files hold no patch surface. seoul_bull's keeps 623 points (57 KB), dino's
  6626 (580 KB) and seattle_backyard's 966 (94 KB). Read as they stand against
  the GT, their camera centres are off by a median of 156 mm, 6 mm and 36 mm;
  seoul_bull's points alignment fits its near points (a median of 46 mm off)
  more closely than its cameras. Their median reprojection error is 0.30,
  0.97 and 0.22 px, where that of the GTs is 0.10, 0.11 and
  0.06 px. kerry_park has no solve file. `CONTRIBUTING.md` § "Test data"
  gives each file's numbers and why the steps run in this order.
  The `_v01` suffix versions the reconstruction the file holds (its
  cameras, poses, points, tracks and patch frames), so a file name always
  means the same reconstruction: a correction of any of those, such as one
  found with SfM Explorer, goes into a new version (`_v02`, …) rather than
  overwriting an earlier one, as seoul_bull's `_v02` sits beside its `_v01`,
  and a solve file is never corrected, so a new solve of a dataset is a new
  version of its solve file.
  A rewrite at the current format version that changes only how the format
  stores that reconstruction or what the format derives from it or from the
  images (a version 16 normal derived from the patch frame, the image
  readings, `float16` storage) keeps the name
  (`specs/formats/format-versions.md`). The fixtures and
  scripts still use the ground truths' `_v01` files; some Python and Rust
  tests of camera models, per-image adjustments and the viewer read
  seoul_bull's `_v02`, a test of the grown-plane normal reads the dino ground
  truth, `tests/test_test_data_solves.py` checks that each solve file loads in
  place with its counts, and no other test or script uses kerry_park's `_v02`
  or the seattle_backyard ground truth. The `seoul_bull_workspace` and
  `kerry_park_workspace` fixtures triangulate at these poses rather than
  solving; only the tests of a solve itself use `kerry_park_solve_once` /
  `kerry_park_camrig_workspace`, which run COLMAP in a child process so an
  abort is a retried attempt rather than a dead pytest worker. Don't run
  `sfm sift`, a solve, an op that reads the SIFT index or the cluster patches
  (Expand All Track Views, from the viewer, `sfm xform` or Python, and Resect Image, from the viewer, MCP or Python), or the
  viewer's *Find matches by SIFT query*, *Create Track Here* or *Find Nearby Tracks*, there
  or over MCP, in any of these four directories: the marker would put their output in
  `test-data`. Such an op or step extracts the features and
  builds the index that are missing, and each of them but Expand All Track Views and the
  SIFT query builds the cluster patches too. Run it on a
  copy of the directory, or Expand All Track Views with `sift_index.enabled` off; a
  test can also pass the photographs (`images=`) or a `WorkspaceCache` whose
  `build_missing` is off, with which Resect Image fails unless the files are there.
- `reports/` — dated snapshots from the audit skills (`audit-hygiene`,
  `audit-specs`, `gui-bug-bash`, `suggest-next-steps`), and findings files
  that changes write for what they find outside their scope. See "Quality
  reports" below.
- `skills/` — the seven project skills (`audit-hygiene`, `audit-specs`,
  `fix-report-findings`, `gui-bug-bash`, `implement-change`,
  `implement-random-idea`, `suggest-next-steps`), checked in here and
  symlinked into `.claude/skills/`. `gui-bug-bash` carries a script that
  launches a viewer on a random port, and drives it with `sfm explorer-call`.
  `audit-hygiene` carries `units.sh`, which lists the audit units it reads
  in full, a budgeted sample of them per run, and `coverage_gaps.py`, which
  lists the largest test-coverage gaps in `main`'s Codecov report.
  `implement-change` makes one change on a branch with an implementer agent
  and an independent auditor agent. `fix-report-findings` picks and orders
  open report findings and runs `implement-change` for each, one branch per
  finding.
- `.github/workflows/` — `ci.yml` (Linux runs `scripts/coverage.sh` as
  parallel jobs, `test-linux-rust` and `test-linux-python`, the former as
  three jobs that divide the tests, mostly sfmtool-core's lib tests, by module
  (`coverage.sh rust bench-and-geometry-bundle-adjust`, `rust colour` for the
  colour model and inconsistent-colour tests, and `rust rest` for every other
  test and the doctests), the latter as three shards that each run
  about a third of pytest's modules (`SFMTOOL_TEST_SHARD=k/3`, read by a hook
  in `tests/conftest.py`;
  `SFMTOOL_TEST_SHARD=2/3 pixi run test` runs one shard locally); each of the
  six uploads its own lcov to codecov, and `codecov.yml`'s `after_n_builds`
  waits for all six. On pushes to main only, `viewer-coverage` runs
  `scripts/coverage.sh viewer` for `sfm-explorer` (instrumented lib tests and `ui_basic`,
  about 20-35 min) and uploads a seventh report under the `viewer` flag, which
  pull requests carry forward;
  Windows and macOS run the same suites without instrumentation, split across
  two matrix jobs that share nothing and so run in parallel — `test-os-rust`
  (`cargo test --workspace` without the doctests, which run only in
  `test-linux-rust`; on each OS it is split again, into `core` for
  sfmtool-core's tests and `rest` for every other crate's, because the
  Windows and macOS runners' builds are CPU-bound) and `test-os-python`
  (`maturin develop
  --release` then `pytest`); the windowed `ui_basic` suite gets a job per platform —
  `ui-test-windows`, `ui-test-macos`, `ui-test-linux`, each running
  `pixi run -e ui ui-test` (the Linux one apt-installs Xvfb and lavapipe
  first); the Rust build is
  cached, saved and pruned by `main` only — the "Rust caches" comment above
  `prune-caches` says why. Two things there are easy to get wrong: a **target**
  cache is keyed on `hashFiles('Cargo.lock', 'Cargo.toml',
  'crates/*/Cargo.toml')`, not the lockfile alone, because feature resolution
  and which targets exist are declared in the *manifests* — key it on the
  lockfile and a feature change silently restores artifacts built under a
  different resolution, which is a full rebuild that the `cache-hit != 'true'`
  save guard then never replaces; and `test-os-rust` and `test-os-python` must
  keep *separate* target-cache prefixes because they build disjoint trees
  (`target/debug` vs `target/release`), as must the two halves of
  `test-os-rust` on each OS, which build different sets of crates. A
  **cargo home** stays keyed on `Cargo.lock` alone, so the two kinds are on different
  generations and
  `ci_prune_caches.sh` takes one hash per call — prune them in separate
  invocations. pixi envs are not cached anywhere), `rerun-no-runner.yml`
  (when a CI run fails only because GitHub never gave some of its jobs a
  runner, it re-runs the failed jobs, at most twice, by
  `scripts/ci_rerun_no_runner.sh`), `publish_to_pypi.yml`. On a pull request
  that is a draft, the build and test jobs are skipped and the required check
  `ci-ok` fails. On one that is ready, `ci-ok` accepts a macOS job that never
  got a runner, with
  a warning naming it, and such a run is not re-run; on a push to main it does
  not (`scripts/ci_ok.sh`; the rule for "never got a runner" is in
  `scripts/ci_no_runner.sh`). Every job in
  these workflows sets `timeout-minutes`, about twice its slowest run seen,
  and a new job needs one too (the comment above `jobs:` in `ci.yml` says
  how the limits were chosen).

## CLI

Run `pixi run sfm --help` to list all subcommands grouped by category
(Workspace / Image Feature / Reconstruction / Visualization / Automation /
Image Processing / COLMAP Interop). Source in
`src/sfmtool/_commands/<name>.py`; specs in
`specs/cli/<category>/<name>-command.md`. `sfm ws` and `sfm camrig` are command **groups**
(`ws` has four subcommands, `ws init`, `ws upgrade`, `ws mipmaps` and `ws clean`; `camrig` has three: `camrig create`,
`camrig cp`, `camrig spherical-tiles`); every other top-level command is flat.
Typical reconstruction flow:

```bash
cd workspace-dir
pixi run sfm ws init .
pixi run sfm sift --extract images
pixi run sfm solve -i images     # incremental SfM
pixi run sfm solve -g images     # global SfM
```

## Quality reports

`reports/` holds dated read-only snapshots produced by the audit skills
(`audit-hygiene`, `audit-specs`, `gui-bug-bash`, `suggest-next-steps`), and
the findings files described below. Treat them as a living
backlog and keep them honest as findings get addressed:

- **Mark off findings in place.** Whenever you act on a recommendation from a
  report, annotate that finding inline rather than deleting it — add a dated
  status line in the established style, e.g.
  `> _Status (YYYY-MM-DD): **Done** — <what changed>, PR #<n>._` (use
  `Partially done` / `Not done` / `Superseded` as appropriate, `Declined`
  with the reason when the finding is wrong or not worth its cost, and
  `Needs decision` naming the choice when it waits on a maintainer). Name the
  PR, or the branch when no PR exists yet, rather than a commit SHA: PRs are
  squash-merged, so a branch commit's SHA is not on `main`. The body of a
  finding stays as the original snapshot; status accretes under its title or
  after its body.
  This is how the existing reports already track progress.
- **A status line goes only under the finding it resolves**, never on a
  summary list, one that repeats findings the report holds in their own
  sections: a Top priorities list, a list of recommended next steps, a
  summary table or an executive summary. A summary list carries no status.
  Each of its items names a finding briefly and links the section that holds
  it, or names that section, rather than restating the finding, and a reader
  finds its status under the finding. A fix that resolves several findings
  adds a line under each. Many fix branches add status lines to one report at
  once, and this keeps each branch's line where only that fix touches it.
- **Two status lines next to each other are separated by a line containing
  only `>`**, so each is its own blockquote paragraph. A new status line goes
  after the last status line of its finding, so adding it edits no line
  already there.
- **A finding discovered during a change goes in a findings file** of its
  own, `reports/YYYY-MM-DD-findings-<branch>.md`, in the same PR as the
  change, as `skills/implement-change/SKILL.md` § "Findings outside the
  change" says, so a later fix round picks it up. The next audit of each
  kind folds that kind's open findings into its snapshot and removes them
  from the file, and the file is deleted when no finding is left in it; that
  is how a findings file is retired. Its resolved findings are removed with
  their section rather than marked in place, as a retired report's are, and
  git keeps them. A findings file left with no findings section, as when two
  audits removed theirs on parallel branches, or whose findings are all
  resolved, is deleted by whoever finds it.
- **A hygiene report also holds three tables**: a coverage table, the date and
  commit at which each audit unit was last read in full, a table of the
  slow tests examined, with their times and outcomes, and a table of the
  test-coverage gaps examined, with their Codecov figures and outcomes. The next
  `audit-hygiene` run chooses what to read from them and copies them forward
  into its own snapshot, so a regenerated snapshot supersedes the old one,
  tables and all. A hygiene report retired with no successor needs nothing
  more: the next run reads its tables back from git history.
- **Retire a report once it has outlived its usefulness — use judgement.** The
  bar is "is this still earning its place as a live backlog?", not "is every last
  box ticked". Retire (delete the whole file, git preserves history) when any of
  these holds:
  - Every finding is resolved or superseded.
  - The substantive findings are resolved and only minor or discussion-grade
    items remain (carry those forward — fold them into a related report, the
    next regenerated snapshot, or an issue — rather than keeping a near-empty
    report alive for them).
  - The report has gone stale against significant code movement, such that
    re-running the audit skill would supersede it more cleanly than annotating it
    item by item. In that case regenerate a fresh dated snapshot and delete the
    old one in the same commit, carrying any still-open findings into the new
    report.

  When you retire a report, say briefly in the commit message why (resolved /
  superseded / stale-and-regenerated) and where any unfinished items went. Don't
  leave fully-actioned or clearly-stale reports lying around, but don't force a
  retirement while a report is still doing useful work tracking real open items.
  A findings file is retired by the audits that fold its findings in, as the
  findings-file point above says.

## Things that can surprise you

- `pixi run test-rust` excludes `sfmtool-py` and `sfm-explorer` (llvm-cov
  limitations). Use `pixi run cargo test --workspace` to cover those.
  `sfm-explorer` splits in two: its `ui_basic` integration tests need a real
  window, while its **lib** tests are headless —
  `scene_renderer/upload/tests.rs` drives real `wgpu` uploads on the `noop`
  backend and `track_view/view/tests.rs` runs whole egui frames through
  `Context::run_ui`, so they need neither a GPU nor a window and run anywhere.
  **That split is a Cargo feature, not a convention**: `ui_basic` is declared as
  an explicit `[[test]]` target with `required-features = ["ui-tests"]`, so a
  plain `cargo test --workspace` builds and runs everything *except* it, and
  `pixi run ui-test` (all three desktop platforms) passes `--features ui-tests`
  to get it. The trap in that arrangement is that cargo **silently skips** a
  `required-features` target rather than erroring, so anything meant to check
  `ui_basic` has to name the feature — which is why the `lint` job's clippy
  invocation carries `--features sfm-explorer/ui-tests` (not `--all-features`,
  which would drag in the Windows-only `directmanipulation` examples). In CI the
  lib tests execute uninstrumented in the `test-os-rust` (Windows/macOS) jobs;
  `ui_basic` has a job per platform (`ui-test-{windows,macos,linux}`). On
  pushes to main only, `viewer-coverage` also runs both on Linux,
  instrumented, through `scripts/coverage.sh viewer`, for the viewer's
  coverage; it takes about 20-35 min, too long for every pull request. That
  mode builds in `target/llvm-cov-viewer` with llvm-cov's continuous mode,
  because `ui_basic` kills each viewer it starts and a killed process writes
  no counters otherwise.
- **`pixi run ui-test` on Linux needs a display and a Vulkan driver.** The
  Linux `ui-test` task routes through `scripts/display_env.sh`, which starts
  Xvfb when neither `DISPLAY` nor `WAYLAND_DISPLAY` is set and is a
  passthrough on a desktop; the `ui-test-linux` job apt-installs `xvfb` for
  it. The viewer also needs a Vulkan ICD (`mesa-vulkan-drivers` for
  lavapipe): Vulkan is the only wgpu backend compiled in for Linux, so without
  one it exits with status 1 and an error saying it could not create the
  window's GPU surface (or find a GPU adapter). See `specs/gui/architecture.md` §
  "Testing".
- Rustdoc warnings are **errors** in a plain `cargo doc` too, not just in
  `pixi run doc`, and the gate documents private items, so a broken link inside
  a private module fails the build. See
  [`specs/STANDARDS.md`](specs/STANDARDS.md#rustdoc-builds-without-warnings)
  for how to write links that build.
- **`sfmtool` and `sfm` load their Python modules lazily.** A public name
  added by a top-level import in `sfmtool/__init__.py` makes `import
  sfmtool` load its submodule, and a command module with no row in
  `cli.COMMANDS` fails `tests/test_lazy_loading.py`. See
  [`specs/STANDARDS.md`](specs/STANDARDS.md#importing-sfmtool-and-sfm-loads-only-what-is-used).
- The Python package is editable-installed, but the native extension
  `sfmtool._sfmtool` is not auto-rebuilt — remember `maturin develop` after
  Rust changes.
- A reconstruction's array getters (`positions_xyzw`, `track_point_indexes`,
  `keypoints_xy`, …) return **read-only** arrays, so write into a `.copy()`
  (and pass that to `clone_with_changes`), never into the getter's result. Each
  copies nothing after its first read on an object: a column held as per-point
  or per-image records is gathered once and the same array returned after
  that, and a column held as one block is a view of it. The list getters
  (`cameras`, `image_names`, …) still build a new list on every read, so read
  those into a local outside any loop. See `specs/python-bindings.md` §
  "Reconstruction array getters".
- `sfm explorer` does not run the same build of the viewer as `pixi run gui`.
  The viewer is compiled into the `sfmtool._sfmtool` extension
  (`run_explorer`), and `sfm explorer` calls it in the `sfm` process;
  `pixi run gui` builds and runs the
  `sfm-explorer` crate's own `sfm-explorer` binary. Both reach
  `sfm_explorer::run_with_args`, so the viewer is the same code, but after a
  viewer change `sfm explorer` shows it only once `pixi run maturin develop
  --release` has rebuilt the extension. See
  `specs/cli/visualization/explorer-command.md`.
- **The viewer can be driven over MCP, and an agent may own its lifecycle.**
  `pixi run gui-mcp <file>.sfmr` hosts a Model Context Protocol endpoint on
  `127.0.0.1:8787` for reading the scene graph, moving the selection and the 3D
  camera, reading the Action Log back, and **screenshotting the window or any
  panel in it** — usually the fastest way to find out whether a solve is wrong
  and *where*. Off unless asked for; see `specs/gui/mcp-server.md`.

  Setup is a human's job, exactly once, because Claude Code binds its MCP
  servers when a session starts:

  ```bash
  claude mcp add --transport http sfm-explorer http://127.0.0.1:8787/mcp
  ```

  A viewer must be listening on that port at the moment a session starts, or
  the server registers as failed and its tools are absent for the whole
  session — `/mcp` says which. **After that the agent can restart the viewer
  freely**: the transport is stateless HTTP, so ending it, rebuilding, and
  relaunching on the same port leaves the registered tools working, since the
  next call is just a new POST into the new process. Launch it *detached* when
  doing that (on Windows, `cmd /c start "" target/release/sfm-explorer.exe
  --mcp 8787 <file>.sfmr`) so it outlives the session that spawned it and is
  still there for the next one. End it **before** rebuilding, since a running
  `.exe` is locked on Windows and `cargo build` fails with `Access is denied
  (os error 5)`. End it with the `quit` tool (`pixi run sfm explorer-call
  --mcp PORT quit` from the shell), which answers before the viewer exits and
  is refused while a reconstruction has unsaved changes; its
  `force_quit_no_confirmation_no_save: true` loses them. Kill the process
  (`taskkill`) only when the viewer does not answer.

  **Without the registration**, or on another port, `pixi run sfm
  explorer-call --mcp PORT TOOL ARGS` calls one tool from the shell and writes
  a screenshot to a file (`specs/cli/automation/explorer-call-command.md`).
  It checks the call against the tool catalog and argument parser compiled into
  the extension, so after changing MCP tools run `pixi run maturin develop
  --release` before calling a `cargo build` viewer, or pass
  `--validate-tool-names-only`; it refuses a viewer whose tool list differs and
  says so.

  Keep the registration at the default `local` scope. A `.mcp.json` committed
  with `--scope project` would point every contributor's session at a loopback
  port that is usually not listening, and hand them a failed server on every
  start.
- The `xform` sub-commands are specced under
  `specs/cli/reconstruction/xform/` rather than as top-level commands.
- Python 3.14 and Rust 1.99 are pinned in `pixi.toml`. That is the
  *development* toolchain, not the MSRV: the workspace declares the lower
  `rust-version = "1.98"` in `[workspace.package]`, and the code must build
  with it ([`specs/STANDARDS.md`](specs/STANDARDS.md#code-builds-at-the-msrv-and-without-the-viewers-mcp-feature)
  says why). The `msrv` job in `ci.yml` builds against that floor, reading the
  version out of `Cargo.toml`, and also checks `sfm-explorer` with
  `--no-default-features`, the only build that compiles the viewer without its
  `mcp` feature, since `sfmtool-py` turns it on for every workspace build. A
  local build passes code that only that job fails. Bumping a dependency can
  raise the floor silently, so trust that job over dependency metadata.
- A workspace can supply per-directory camera intrinsics via
  `camera_config.json` files; resolution is closest-ancestor-wins, capped at
  the workspace root. See `src/sfmtool/camera/config.py` and
  `specs/workspace/camera-config.md`. When such a file (or a covering
  `.camrig`) supplies the camera in a `solve` / `match` / `to-colmap-db`
  invocation, `--camera-model` refits that camera to the model it names rather
  than replacing it.
- A workspace's rigs are described only by `.camrig` files. `solve`, `match`,
  `to-colmap-db`, `pick-images` and `estimate-intrinsics` stop on a
  `rig_config.json` at the workspace root, naming the `sfm camrig cp` command
  that converts it; that converter is the file's only reader
  (`specs/workspace/rig-config.md`).
- **A change to a file format follows `specs/formats/format-versions.md`.**
  Even a new optional entry or a new legend name changes the format's
  version, and the change brings its reader conversion, `sfm ws upgrade`
  support, tests and spec sections with it. A reader accepts the current
  version and every version the previous release wrote, refusing a file of
  those versions only for breaking a rule its format spec states; an older
  version is dropped one release after the release notes announce it, so a
  format spec's migration subsections disappear while its Version History
  stays.
