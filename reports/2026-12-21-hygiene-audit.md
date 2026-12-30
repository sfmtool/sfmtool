# Hygiene audit, 2026-12-21

This is a read-only survey of the tree at `5632b37d` (`main`). It follows `skills/audit-hygiene/SKILL.md` and uses the words in `specs/GLOSSARY.md`. It replaces `2026-11-13-hygiene-audit.md`: every still-open finding of that report is carried below with its status lines and with figures re-measured at `5632b37d`, and the findings it had already closed are counted under "Closed since the last snapshot". It also folds in the `## Hygiene` sections of five findings files (listed under "Folded from findings files"). Bundle-adjustment code and specs were outside this run's scope, since another change owns them: no unit, hit or figure in `geometry/bundle_adjust*`, `reconstruction/bundle_adjust*`, the bundle-adjust bindings, `bundle_adjust_prompt.rs` or the bundle-adjustment specs was read or re-measured, and the findings files about them were left as they are.

**Sample:** 3 of 381 units read in full, 14,407 of 1,028,647 lines (11,437 in units and about 2,970 in dives), against a budget of 15,000 lines. Seed `21221`; the draw's pool was never read (377 units), and no drawn unit fit in what was left. Pulled in by mechanical hits (48 units; new and total kept hits, from checks 3, 4, 9, 12, 13, 18, 19 and 20):
- `crates/sfmtool-core/src/features/kdforest (rest)`: 3 new, 3 total (check 12).
- `crates/sfmtool-core/src/features/optical_flow (rest)`: 2 new, 3 total (check 12).
- `crates/sfmtool-core/src/features (rest)`: 2 new, 2 total (check 12).

Pulled in by churn: `crates/sfmtool-matches-format/src (rest)`, 2,641 changed lines of 4,699 (0.56), also pulled in by a hit, not read (over budget). Named by the user: none.

Slow-test dives (the three slowest Python phases of check 21; no Rust test over 60 s was dived, see check 21):
- `tests/test_strips_photographs.py::test_compare_strips_say_when_they_decode_photographs_again` — 97.07 s, local pytest on a loaded machine (14.3 s alone), about 1,100 lines read.
- `tests/test_camera_config_cli.py::test_solve_uses_camera_config` — 84.68 s, local pytest on a loaded machine (10.0 s alone), and
- `tests/test_solve.py::test_solve_incremental` — 75.92 s, same (6.9 s alone); the two share their fixtures and were dived together in about 1,870 lines.

Skipped as examined in the last 30 days: none. Drawn: none.

The dives were run before pool 1 was sized, which this run did out of order: they took about 2,970 lines where pool 1's fill would have left 799 of the budget, so one fewer pool-1 unit was read than the order allows. `crates/sfmtool-core/src/reconstruction/data (rest 1)` (2,764 lines), the next unit of pool 1, was not read.

Pulled in, not read, over budget (45 units): `crates/sfmtool-core/src/reconstruction/data (rest 1)`, `tests/rust_bindings/geometry (rest 1)`, `crates/sfmtool-core/src/spherical (rest)`, `crates/sfmtool-py/src/reconstruction (rest)`, `crates/sfm-explorer/src (rest 3)`, `crates/sfm-explorer/src/intrinsics_detail (rest)`, `crates/sfmtool-camrig-format`, `crates/sfmtool-core/src/analysis/pick_images/source`, `crates/sfmtool-core/src/bench/nearby (rest 2)`, `crates/sfmtool-core/src/bench/tests (rest 2)`, `crates/sfmtool-core/src/camera/photograph_cache (rest 1)`, `crates/sfmtool-core/src/geometry/reconstruction_growth (rest)`, `crates/sfmtool-core/src/geometry/translation_averaging`, `crates/sfmtool-core/src/patch (rest 1)`, `crates/sfmtool-core/src/patch/keypoint_subpixel (rest)`, `crates/sfmtool-core/src/patch/member_coherence`, `crates/sfmtool-core/src/patch/normal_refine`, `crates/sfmtool-core/src/reconstruction/colour_model (rest)`, `crates/sfmtool-core/src/reconstruction/colour_model/calibrate`, `crates/sfmtool-core/src/reconstruction/data/demo_scene`, `crates/sfmtool-matches-format/src (rest)`, `crates/sfmtool-py/src/spatial`, `crates/sfmtool-sfmr-format/src/read`, `crates/sfmtool-sift-format`, `src/sfmtool (rest 1)`, `src/sfmtool (rest 2)`, `src/sfmtool/analyze`, `src/sfmtool/colmap`, `src/sfmtool/rig`, `crates/sfmtool-core/src/patch/blur_matched`, `crates/sfmtool-core/src (rest)`, `crates/sfmtool-core/src/bench/fill_surface_gaps`, `crates/sfmtool-core/src/camera/distortion (rest)`, `crates/sfmtool-core/src/camera/intrinsics`, `crates/sfmtool-core/src/camera/sampler`, `crates/sfmtool-core/src/features/sift/gray`, `crates/sfmtool-core/src/patch (rest 2)`, `crates/sfmtool-core/src/patch/cluster_refine (rest)`, `crates/sfmtool-core/src/patch/reference_view`, `crates/sfmtool-core/src/reconstruction (rest 2)`, `crates/sfmtool-core/src/reconstruction/data (rest 2)`, `crates/sfmtool-core/src/reconstruction/edit`, `crates/sfmtool-core/src/reconstruction/edited`, `crates/sfmtool-core/src/spherical/tile_rig`, `crates/sfmtool-sfmr-format/src (rest)`.

The mechanical checks below cover all 381 units. Code in the 378 units not read is acquitted only by those numbers, not by this report's silence.

Test-coverage gaps from Codecov's report of `c91a6de7` (2026-12-21; the commit audited is `5632b37d`, whose Codecov report was skipped with 5 of its 6 uploads): `crates/sfm-explorer/src/dock.rs` — 65.63%, 465 missed lines, about 2,300 lines read; `crates/sfm-explorer/src/viewer_3d/input.rs` — 66.13%, 212 missed, about 900 lines read; `crates/sfmtool-kdf-format/src/read.rs` — 88.00%, 159 missed, about 1,800 lines read. Skipped as examined at the same coverage: none.

**Findings files handled by the fix-1220 round.** A fix round is working on the findings in the following files on branches `fix-1220-*`, so this report leaves them as they are and does not repeat their findings: `2026-12-12-findings-sort-images-by-name.md`, `2026-12-14-findings-egui-0.38.md`, `2026-12-15-findings-colour-model-joint-keep-rule.md`, `2026-12-16-findings-fix-1216-20-fill-surface-gaps-script.md`, `2026-12-18-findings-masked-plane-colour-bit-rule.md`, `2026-12-18-findings-masked-plane-colour-fit.md`, the six `2026-12-19-findings-fix-1219-*.md` files (05, 08, 11, 12, 13, 16), `2026-12-20-findings-retriangulate-consensus-viewer.md`, and every `2026-12-20-findings-fix-1220-*.md` file. The findings files about the bundle adjustment are likewise left as they are.

**Test environment note.** The full `pixi run test` of this run passed (5,262 passed, 2 skipped), but it shared the machine with another agent's builds and test runs, so its phase times run three to eleven times higher than the same tests alone. Check 21 gives the loaded times as measured and the dives give each test's time alone, taken twice; the Rust times come from CI, not from this machine.

## Mechanical numbers

The tree has grown since 2026-11-13: Rust 1,336 files and 845,219 lines (was 994 and 575,485), 381 audit units (was 257), 290 spec Markdown files (was 246). 566 commits landed between `929b62f0` and `5632b37d`.

1. **Doc density** (lines starting `//`): `sfmtool-progress` 33.3% (was 29.8), `sfmtool-py` 28.2% (26.5), `sfmtool-core` 20.0% (20.6), `sfm-explorer` 18.5% (19.0); the format crates and `sfmtool-colmap` within a point of their 2026-11-13 figures.
2. **Doc-to-body ratio per item**, every `fn` counted: `sfmtool-py` outside the bench 1,346 functions, 332 over 0.5×, 42 over 2× (was 28), 37 with 30 or more doc lines (was 46).
3. **Duplicate long lines** (40 or more normalized characters, in 2-4 files): 34 file pairs share 20 or more lines, 13 of them at 50 or more characters. Kept pairs are in the findings ("Share the colour calibration's render driver…", "Share the new test fixtures the duplicate scan found", and the re-measured "Share the copied blocks…"); the sfmr / matches `read` / `write` / `verify` pairs, the DirectManipulation examples and the same-module test splits are acquitted as on 2026-11-13.
4. **Parallel families** (lines of 30 or more characters): the format crates' `check_version` (kept, "Check the format version window once…"); `bench/{refine_normals,refit_points,fill_surface_gaps}.rs` (80 identical lines, in the carried "Share the copied blocks…"); `bench/{evaluate,fit}.rs` 79 (in the carried "Fold the bench error enums"); `patches/{localize,refine}_keypoints.rs` 81 (in the carried "Resolve patch views…"). The `prof.rs` family is acquitted, under "Explicitly not flagged".
5. **Convention tallies.** `mod.rs` files 43 (was 44) against 338 modules in the `foo.rs`-beside-`foo/` form (was 245). License headers 1,920 of 1,920. Extra test files: 26 `<topic>_tests.rs` (was 8) against 16 `tests/` directories and 343 `tests.rs` (finding "Decide one layout for a module's extra test files"). Settings structs, `indexes` / `indices` and error capitalization are in their carried findings.
6. **Public-name leaks:** 0 Python-visible names end in `_py`, `_rs`, `_impl` or `_inner`; 0 implementation suffixes in 444 CLI flag uses (228 distinct flags); the five sibling-flag disagreements remain (carried finding).
7. **Reference integrity:** all 1,190 `specs/…` citations in code resolve (was 780); 290 specs, every one listed in its area README; 447 README links, 0 broken.
8. **Glossary conformance:** 152 probes, 94 with no hit. Residue kept in "Name the demo scene's angle limit `max_viewing_angle_deg`" and "Rename the growth loop's private helpers off the retired step names"; the fix-1219-13 file and the folded "Clear 'world units'…" finding hold the rest.
9. **Points at infinity:** Rust library `positions_xyz\b` 31, `/ w` 19 (and 6 in the viewer), public signatures taking point slices 15; Python `positions_xyz` 31, `[:, :3]` 4, `/ w` 0; 17 reads of the `recon.positions` getter. 2 kept, the two blocks of `analyze/summary.py` in the finding "Leave points at infinity out of `sfm summary`'s position and nearest-neighbour statistics, with a count".
10. **Progress coverage:** 86 of 160 long-running public functions take a `&Progress`, counted this run over a new denominator (functions that loop over a whole reconstruction, file or image set), so the figure does not compare with 2026-11-13's 31 of 230. `Progress::none()` in non-test library code: 74 (core 19, py 33, viewer 20, progress 2); 4 inside a function with its own Progress in scope, all acquitted (each a short read whose caller reports the phase). New kept hits: the optical flow entry points and the cluster matcher's clustering and expansion (findings).
11. **Progress variants:** `_with_progress`, `_without_progress`, `_no_progress`, `_silent`, `Option<&Progress`, `verbose: bool`, `show_progress`: 0 each; 0 kept.
12. **Caller-input panics** (non-test; assert / expect / unwrap / panic! / from_row_slice / `# Panics`, comment and doctest lines left out): core 110 / 326 / 48 / 7 / 3 / 36 (was 232 / 161 / 65 / 6 / 5 / 86); py 0 / 55 / 4 / 0 / 14 / 0; sfmr-format 2 / 17 / 18 / 0 / 0 / 1; matches-format 0 / 10 / 0 / 0 / 0 / 0; kdf-format 0 / 26 / 17 / 0 / 0 / 0; sift-format 0 / 1 / 0; camrig-format 0 / 2 / 0; colmap 0 / 0 / 4; sfmr-patch-format 0 / 5 / 0; viewer `cli/` + `mcp/` 1 / 99 / 0 / 1 / 2 / 0. "panic(s)" on 78 lines in 38 spec files. Kept: the `KdForest`, optical-flow, covisibility, translation-averaging, `relax_sphere_points` and `.kdf` tree-index sites (findings), and the carried survey.
13. **Python over bindings:** 366 top-level Python functions and classes in 142 files use a binding name; 21 root `_LAZY_NAMES`; 4 kept (convention renames, patch keypoint lookups, `resample_atlas_to_equirect`, and the minor `_image_load.flow_gray`).
14. **Format I/O table:**

    | Format | read | read_metadata | write | verify |
    |---|---|---|---|---|
    | sfmr | fileio | fileio | fileio `(path, data, zstd_level, skip_recompute_depth_stats)` | fileio `(bool, errors)` |
    | sift | fileio, `progress` | fileio | fileio, `progress` | fileio `(bool, errors)`, `progress` |
    | matches | fileio | fileio | fileio | fileio `(bool, errors)` |
    | camrig | fileio | fileio | fileio, path first | fileio `(bool, errors)` |
    | kdf | fileio | fileio `read_kdf_metadata` | fileio `(forest, path, …, compression_level)` | fileio `(bool, errors)` |
    | sfmr-patch | fileio | fileio | fileio `(path, data)` | fileio `(bool, errors)` |

    `write_kdf` is the one row whose argument order and level name differ (carried finding "Make the format binding signatures match…").
15. **Documented exceptions:** 99 raw hits (AGENTS.md 1, specs 45, Rust docs 50, Python 3), about 30 of them "exception" in the Python-error sense; 6 kept (5 in the new finding, `set_window_layout` in the carried one).
16. **Viewer visibility:** 0 bare `pub` fields outside `CatalogTool`'s 5 and `ToolExample`'s 2, both wire types the catalog test reads; 0 bare `pub` in Windows-only code.
17. **Build and import gates:** `[lints] workspace = true` in 12 of 12 crates; `cargo check -p sfm-explorer --no-default-features` passed with 0 warnings; `tests/test_lazy_loading.py` and `tests/test_module_layout.py` passed in the full suite; `cargo test -p sfmtool-core --test license_headers` passed. 0 imports of `_`-prefixed `sfmtool` names in spec examples.
18. **Medians and quantiles:** `cargo test -p sfmtool-core --lib numeric` did not finish: its build of `sfmtool-core`'s lib tests was still compiling after 70 minutes on a machine shared with three other checkouts' builds, and was stopped; CI's `test-linux-rust` runs it on every pull request. Pattern counts: `select_nth` 6, `[n/2]` 4, fraction-to-index 8, interpolation position 0; 0 kept. Allowlists: `ORDER_STATISTIC_ALLOWLIST` 9, `MEDIAN_ALLOWLIST` 29 (was 19), `QUANTILE_ALLOWLIST` 5 (was 4).
19. **Numeric precision:** `f64::from(` 415 lines in 139 files, `vec![0f64` 54 in 18, `Vec<f64>` 589 in 176, `= 0.0f64` 25 in 13, `.sum::<f32>` 16, `as f64 / 255` 0, rayon float reductions with a varying order 0; 2 kept in the units not read (member-coherence ZNCC and the subpixel Jacobian), and 2 from the units read (the k-d forest variance and the optical flow kernels).
20. **Tests that cannot fail:** Python `is not None` 191, Rust `is_some()` 277, self-comparisons 0, holds and waits 21 Python and 85 Rust; kept: the pick-images waits with no timeout, the two `"a tile at a time"` assertions, and from the units read the k-d forest calibration, the optical-flow initial-flow and variational tests, and the cluster distance tests.
21. **Test time:** 282 Python setup or call phases over 5 s, 3,991.2 s in all (was 101 and 998.1 s), measured under the load the environment note gives. The slowest: `tests/test_strips_photographs.py::test_compare_strips_say_when_they_decode_photographs_again` 97.07 s, `tests/test_camera_config_cli.py::test_solve_uses_camera_config` 84.68 s, `tests/test_solve.py::test_solve_incremental` 75.92 s, `tests/patch/test_cluster_patches.py::test_enriched_output_states_the_refinement` 70.75 s, the setup of `test_matches_member_order` 68.35 s, `test_cluster_patches_end_to_end` 66.24 s, `tests/camrig/test_camrig.py::test_solve_uses_camrig` 65.59 s. 30 Rust tests over 60 s in `test-linux-rust` of CI run 50752165220 (`c91a6de7`): the three `bench::tests::stored_bitmap` tests examined on 2026-11-13, 2 `pick_images` tests, 2 `observation_reading` tests, 13 `colour_model` tests, 6 `inconsistent_colour` tests, and 1 bundle-adjust test outside this run's scope. CI's figure is the coverage build on shared cores and does not resolve times past 60 s; the dives took the three slowest Python tests, whose time alone was still 7 to 15 s, and the new Rust tests over 60 s are left for the next run.
22. **File format versions:** current and oldest read: sfmr 21 and 16, matches 10 and 10, camrig 2 and 2, kdf 4 and 3, sift 2 and 2, sfmr-patch 1 and 1 (new since v0.4.1). Each oldest read version is the version the last release (v0.4.1) wrote, or older. Every format spec has a "Format versions" section and a "Version History"; `test-data` `.sfmr` files are versions 16 to 18 and its `.camrig` version 2, all read. Branches on a format version outside the format crates appear only in `workspace/upgrade/plan.rs`, which is where `sfm ws upgrade` decides what to rewrite. 0 kept.

## Findings in the units read this run

### `crates/sfmtool-core/src/features/kdforest (rest)` (read in full)

All 9 files (3,517 lines) of `crates/sfmtool-core/src/features/kdforest/` outside `persistent.rs`, `constellation.rs` and the other units were read in full: `mod.rs`, `build.rs`, `search.rs`, `distance.rs`, `calibrate.rs`, `neighbor_index.rs` and their three test files. The binding `crates/sfmtool-py/src/spatial/kdforest.rs`, the lazy twin in `persistent.rs` and the callers in `cluster_match` and `pick_images/frame_pair.rs` were read where a finding needed them.

**Make `KdForest`'s build and batch searches return an error for bad input, as `LazyKdForest` does**
- Location:
  - `crates/sfmtool-core/src/features/kdforest/mod.rs:216-235` (`build`), `:387-404` and `:519-520` (`search_batch_with_distances_ordered`), `:487-494` (`search_batch_inner`), `:433-434` (`tree_leaves`); `search.rs:294` (`run_query`, reached by the public `search`); `calibrate.rs:50` (`calibrate_max_leaf_checks`).
  - Copies of the checks: `crates/sfmtool-py/src/spatial/kdforest.rs:73,137,207`; `crates/sfmtool-core/src/analysis/pick_images/frame_pair.rs:195-212` (`validate_forest`).
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics), and validation done only in the binding.
  - `build` asserts on seven properties of its input: the point count against `n_points * dim`, `dim > 0`, `dim <= u16::MAX`, `n_points <= u32::MAX`, `num_trees > 0`, `split_dim_candidates > 0` and `leaf_size > 0`. It returns `Result<_, Cancelled>`, so it has no way to report them, and no function in the unit has a `# Panics` section.
  - From Python: the binding checks only `dim == 0`, `num_trees` and `leaf_size`, so `sfmtool.spatial.KdForest(np.zeros((1, 65536), np.uint8))` reaches the `u16` assert inside `progress::run` and raises `PanicException`; `query(..., k=2**62)` asks `vec![u32::MAX; n_queries * k]` (`mod.rs:493`) for more than `isize::MAX` bytes, a capacity-overflow panic. Found by reading; no probe was run.
  - In the ordered search an out-of-range `order` entry panics by indexing (`mod.rs:520`), and a repeated entry is caught only by a `debug_assert!`, so a release build returns padding rows for the queries it skipped. `tree_leaves(tree)` indexes `self.trees[tree]` unchecked; only the binding's `leaf_layout` checks.
  - `pick_images` keeps its own `validate_forest`, which copies three of `build`'s asserts, and `cluster_match` passes `params.forest` to `build` unchecked.
  - The file-backed twin `LazyKdForest::search_batch_with_distances_ordered` (`persistent.rs:603-625`) already returns `KdfError::InvalidQuery` for a wrong `order` length, an out-of-range or repeated entry, a wrong query length and a shape overflow, so the two `NeighborIndex` implementations, documented to answer identically, do not.
- Proposed fix: a `KdForestError { InvalidInput { name, reason }, Cancelled }` with a hand-written `Display` and `From<KdForestError> for KdfError`; return it from `build`, the three batch searches, `search`, `calibrate_max_leaf_checks` and `tree_leaves`; use `checked_mul` for `n * dim` and `n_queries * k`, and check `order` as a permutation in one O(n) pass, as the lazy twin does; a `KdForestParams::validate()` that replaces `frame_pair::validate_forest`; the binding drops its copies and maps the error with `value_err`.
- Effort: medium.
- Risk: low — about six call sites gain a `?` (`cluster_match`, `frame_pair`, `sfm-explorer/src/sift_index.rs:472`, the benches and the tests).

> _Status (2026-12-22): **Done** — `KdForest`'s `build`, its searches, `tree_leaves` and `calibrate_max_leaf_checks` return `KdForestError`, whose `InvalidInput` names the argument and the reason and whose `Cancelled` stays separate. `KdForestParams::validate` replaces `pick_images`' `validate_forest` and the binding's parameter check, and also refuses more than 1024 trees, since a `num_trees` of `2**32` allocated until the machine ran out of memory. A batch search of either forest refuses a `k` above 1024 (`MAX_NEIGHBORS`), since it fills `n_queries * k` slots whatever the number of points, so the cluster matcher refuses a `d` above 1023; a build refuses more than `i32::MAX` points, past which its `u32` node and sample indexes could wrap. `LazyKdForest` makes its query checks through the same functions, which also makes its `k = 2**62` an error, not a capacity-overflow panic. The binding keeps only its query width check, which the core's flat array cannot make. Branch `fix-1220-18-kdforest-input-errors`._

**Test that the calibrated leaf-check budget is the smallest that meets the target**
- Location: `crates/sfmtool-core/src/features/kdforest/tests.rs:377-411` (`calibration_finds_a_budget`), `:767-822` (`calibration_counts_its_passes_and_stops_when_asked`); the code they guard is `calibrate.rs:78-85`.
- Problem: the function's contract is the smallest budget that reaches the target precision, and no assertion checks that. With the bisection changed so both branches move `lo` up (`lo = mid + 1` in place of `hi = mid`), it returns `n_points` after the same number of passes, and both tests still pass: the budget is in `[1, n]`, meets 0.9 on the sample, takes 2 to 11 counted passes, and is the same across two runs. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: in `calibration_finds_a_budget`, when `budget > 1`, assert that `budget - 1` has precision below 0.9 on the same sample, and assert `budget < n`, which the 600-point seed allows.
- Effort: low.
- Risk: low — test only.

**State why the k-d forest's variance estimate accumulates in `f64`**
- Location: `crates/sfmtool-core/src/features/kdforest/build.rs:161-162,433-464` (`estimate_variances`); `distance.rs:57-58` (`ForestScalar::to_f64`).
- Problem: the estimate sums at most 100 sampled rows (`VARIANCE_SAMPLE`) per dimension per node, and only the order of the top 5 variances is used. For `u8` coordinates each Σx² is at most 6.5·10⁶, exact in `u32` or `f32`; for `f32` coordinates far from the origin, `E[x²] − mean²` cancels in `f32`, which is a reason for `f64`. Neither reason is written where the precision is chosen. [Numeric precision is the smallest the use justifies](../specs/STANDARDS.md#numeric-precision-is-the-smallest-the-use-justifies).
- Proposed fix: state the cancellation reason in `estimate_variances`' doc; optionally give `ForestScalar` an exact integer path for `u8`.
- Effort: low.
- Risk: low if only the reason is written; medium if the arithmetic changes, since near-tied dimension choices can flip and change every newly built tree for a given seed.

Not flagged, read in full on 2026-12-21: 9 of 9 license headers; longest file `tests.rs` (822 lines), longest function `search_batch_inner` (79 lines, `mod.rs:477-555`); each file one concern. `build`, the three batch searches and `calibrate_max_leaf_checks` take a `&Progress`, report and can be cancelled, and the `KdForest` constructor and `query` bindings take `progress`; no progress variants. `median_value` and the `top_dims` top-k cut are on `MEDIAN_ALLOWLIST` and `ORDER_STATISTIC_ALLOWLIST`. The `u8` distance kernels are exact `i64`; the `f32` distance is a sum of at most 128 terms in the interface's own type; `cutoff_sq`'s `f64` tolerance is stated and tested. `build/tests.rs`'s `reference` module copies about 85 lines of the build on purpose, as the frozen oracle its doc names. `kdforest/mod.rs` is a `mod.rs` and `KdForestParams` a `*Params` (both under the carried "Convert the remaining `mod.rs` files and rename the settings structs"); `indices` 13 lines against `indexes` 2, all internal. The "Merge the progress-variant pairs" fix holds: `persistent.rs:693` has one `self_join_with_distances`. `KdForestF32` has no caller outside `kdforest/` but `LazyKdForestF32`, which serves the `.kdf` `float32` scalar type. Points at infinity do not reach this unit. No test writes files.

### `crates/sfmtool-core/src/features/optical_flow (rest)` (read in full)

All 13 files (3,973 lines) of `crates/sfmtool-core/src/features/optical_flow/` outside `gpu/` were read in full, with the bindings in `crates/sfmtool-py/src/flow/optical.rs` and the relevant parts of `specs/core/features/optical-flow.md` and `gpu-optical-flow.md`.

**Refuse an empty or mismatched flow field instead of panicking in `advect_points` and `compose_flow`**
- Location: `crates/sfmtool-core/src/features/optical_flow/flow_field.rs:27-30` (`FlowFieldRef::from_slices`), `:55-71` (`FlowFieldRef::sample`), `:177-180` (`FlowField::from_split`), `:48-51,150-159` (`get` / `set`); `mod.rs:373-383` (`compose_flow_ref`); `image.rs:34-38` (`matcher_gray_from_rgb`), `:55-56` (`GrayImage::new`), `:74-75` (`GrayImage::from_u8`); the bindings `crates/sfmtool-py/src/flow/optical.rs:300-325,355-382`.
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
  - New, reachable from Python: `FlowFieldRef::sample` clamps with `v.clamp(0, w - 1)`, and for a field of width or height 0 that is `clamp(0, -1)`, which panics. So `sfmtool.flow.advect_points(np.zeros((1, 2), np.float32), np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32))` raises `PanicException`. In `compose_flow_ref`, `par_chunks_mut(0)` trips rayon's "chunk_size must not be zero" assert, so `compose_flow` on `(H, 0)` arrays panics too. The bindings check that the shapes match each other but not that they are non-empty. Found by reading; no probe was run.
  - `from_slices`, `from_split` and `compose_flow_ref` assert on lengths and sizes with no `# Panics` and no `Result`; the bindings make the checks, so validation lives only there. `get` / `set` index unchecked, so a column past the width reads or writes the next row.
  - Carried from the `# Panics` survey: `matcher_gray_from_rgb` still documents `# Panics` on the `rgb` length, and `GrayImage::from_u8` (and `GrayImage::new`, the same pattern) assert with no `# Panics`. Their bindings pass sizes taken from the array shape, so these are reachable from Rust only.
- Proposed fix: `from_slices` and `from_split` return `Result<_, OpticalFlowError>` with variants for a length mismatch and an empty field; `compose_flow` / `compose_flow_ref` return a `Result` in place of the `assert_eq!`; the bindings map with `value_err`; `get` / `set` become `pub(crate)` beside an `Option`-returning public `get`, as `GrayImage::get_pixel` already is; `GrayImage::new`, `from_u8` and `matcher_gray_from_rgb` return a `Result`.
- Effort: low.
- Risk: low — Rust callers (the bindings and the doc example at `mod.rs:33`) gain a `?`.

> _Status (2026-12-22): **Done** — every constructor of `GrayImage`, `FlowField` and `FlowFieldRef`, `matcher_gray_from_rgb`, `sift::gray_from_rgb`, `compose_flow` and `compose_flow_ref` return an `OpticalFlowError` for a size with no pixels or a side over `MAX_SIDE` (2^29), data of another length or fields of different sizes, and the bindings raise it as `ValueError`; `FlowField::get` returns `None` past the field, and its setter is private to the crate. The probe confirmed both panics and found three more defects, fixed too: an initial flow of 1e10 or infinity made `compute_optical_flow_with_init` read memory outside the image and end the Python process; a refined GPU run whose levels were all smaller than a patch, and a GPU level over 1,048,560 pixels a side or, with refinement, over 8,388,608 pixels, raised a wgpu validation panic, and such levels now run on the CPU; `extract_sift` on a grey `(H, 0)` array panicked. Branch `fix-1220-19-flow-empty-fields`._

**Give the optical flow entry points a `&Progress`**
- Location: `crates/sfmtool-core/src/features/optical_flow/mod.rs:124` (`compute_optical_flow`), `:137` (`compute_optical_flow_timed`), `:412` (`compute_optical_flow_with_init`); bindings at `crates/sfmtool-py/src/flow/optical.rs:96,199,412`.
- Problem: each runs DIS and variational refinement over a whole image pyramid; `specs/core/features/gpu-optical-flow.md:329` measures 1,300 ms on the CPU for a 3840 × 3840 `high_quality` pair, and `finest_scale: Some(0)` costs more. None takes a `Progress` and no binding takes `progress=None`, so a call cannot be shown or cancelled. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: a `progress: &Progress` on the one driver the next finding proposes, reporting a `levels` count and checking for cancellation between levels and between the DIS and variational stages, returning a new `OpticalFlowError::Cancelled`; the bindings run through `progress::run`.
- Effort: medium.
- Risk: low — signature changes for the bindings, `benches/optical_flow.rs` and the doc examples.

> _Status (2026-12-25): **Done** — the three Rust entry points already took a `&Progress` and returned `OpticalFlowError::Cancelled`. They now also report, after each pyramid level and after a GPU batch, a count of the `pixels` solved rather than of levels, since the finest level takes half or more of the levels' time, and look for a cancel before a GPU batch and before returning, so one made while the batch or the last level runs is answered. `sfmtool.flow`'s three `compute_optical_flow*` functions take `progress=None` and run through `progress::run`, which polls for signals. The flows are unchanged. The Python loops over many flows take no `progress` of their own: `reports/2026-12-25-findings-fix-1220-32-flow-progress.md`. Branch `fix-1220-32-flow-progress`._

**Merge the three coarse-to-fine level loops into one driver**
- Location: `crates/sfmtool-core/src/features/optical_flow/mod.rs:229-251` (CPU levels before the GPU levels), `:302-324` (the all-CPU path), `:445-455` (`compute_optical_flow_with_init`); `VariationalParams` built at `dis.rs:82-90`, `:178-186` and `mod.rs:102-108`; the forwarder `dis.rs:41-50`.
- Problem: three loops do the same steps (upsample, `resize_flow_to`, `refine_flow_at_level`), and only the first two record timing. `compute_optical_flow_with_init` is a near-copy of `compute_optical_flow_timed` (pyramid build, level loop, final upsample) that never takes the multi-level GPU path, so a GPU caller with an initial flow uploads and reads back the flow at every level. The per-level `VariationalParams` is built three times, carrying the `saturating_mul(scale_index + 1)` rule twice, and `refine_flow_at_level` only forwards to `refine_flow_at_level_inner`.
- Proposed fix: one private `run_levels(pyr_a, pyr_b, flow, levels, params, gpu, &mut timing)`; `compute_optical_flow_with_init` calls the timed driver with an `Option<&FlowField>` seed; `VariationalParams::for_level(&DisFlowParams, scale)`; inline `refine_flow_at_level_inner`.
- Effort: medium.
- Risk: medium — the GPU branch's seed-level pyramid and final-upsample flag must keep their behaviour; the `gpu/tests.rs` CPU/GPU parity tests cover it.

> _Status (2026-12-25): **Done** — the three flow functions run one driver, `solve_flow`, whose `run_levels` is the only loop over levels outside the GPU batch, and `VariationalParams::for_level` builds the per-level parameters (`refine_flow_at_level_inner` was already gone). A refined GPU run from an initial flow now takes the batch too: 83 ms instead of 126 ms with `high_quality` on Dino Dog Toy 42 to 44. Its flow is further from the CPU's than before but fits the images as well, and the parity test of such a run accepts 0.1 px. Every other result is byte-identical to before. Branch `fix-1220-31-flow-level-driver`._

**Keep one central-difference gradient and one flow warp**
- Location: `crates/sfmtool-core/src/features/optical_flow/dis.rs:198-234` (`compute_gradients`, scalar) beside `variational.rs:618-704` (`compute_image_gradients`, SSE2 with scalar borders); `interp.rs:44-64` (`#[cfg(test)] warp_image`) beside `variational.rs:747-763` (`warp_by_flow`).
- Problem: the two gradient functions compute the same clamped central differences, and DIS uses the slower scalar copy at every level. `warp_image` has the same 13-line body as `warp_by_flow` and exists for one test (`interp/tests.rs:96-110`), which so checks a copy rather than the warp the solver uses.
- Proposed fix: DIS calls `compute_image_gradients`, after a guard for `w == 1` or `h == 1` (`gradient_row_scalar` reads `data[base + 1]`, and DIS can reach a one-pixel level with `patch_size` 1); `warp_by_flow` becomes `pub(super)`, `warp_image` goes, and the test calls `warp_by_flow`.
- Effort: low.
- Risk: low — identical results by construction; the `dis/tests.rs` gradient tests guard it.

**Make the initial-flow and variational tests able to fail**
- Location: `crates/sfmtool-core/src/features/optical_flow/tests.rs:503-532,534-571`; `variational/tests.rs:6-31,45-61`; `dis/tests.rs:274-296`.
- Problem: they still pass if `compute_optical_flow_with_init` returns `initial_flow.clone()` or `variational_refine` returns at once. `test_compute_optical_flow_with_init_identical` starts from a flow of (1, 1) and asserts a magnitude under 2; `test_compute_optical_flow_with_init_shift` starts from (3, 0), the true flow, so the fixture already meets its assertion; `test_variational_refine_doesnt_crash` and `test_zero_flow_for_identical_images` start from zero flow on identical images; `test_variational_small_image_noop` passes with its `w < 3 || h < 3` guard removed, since a constant 2 × 2 image gives a zero update. The variational SSE2 kernels (`jacobi_row_interior_sse2`, `gradient_row_interior_sse2`) have no parity test against their scalar paths, where DIS has three. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: seed the shift test with (1.5, 0) and assert it lands within 0.5 of 3; on identical images assert the result is below the seed's magnitude (for example under 0.5); a variational test that refines a perturbed flow on `smooth_texture` and asserts the warp residual drops; scalar-against-SSE2 tests of the Jacobi and gradient rows on a pseudo-random image whose width is not a multiple of 4; an assertion that depends on the small-image guard.
- Effort: low.
- Risk: low — test only.

> _Status (2026-12-26): **Done** — every test named here is replaced by one that starts from a wrong flow: one initial flow of (1.5, 1) must reach a shift of 0 and one of 3 px, a DIS level must remove a wrong flow between identical images, and `variational_refine` must lower the warp residual and the flow error of an offset flow. The small-image guard is tested with a textured image and a non-zero flow at six sizes under 3 pixels on a side. `jacobi_row_interior_sse2` is compared with the scalar pixels within the rounding of its other order of additions, and `gradient_row_interior_sse2` with the scalar row to the last bit, at widths 3 to 13. Also replaced, as tests that a function doing nothing passed: the identical-image test from zero flow, the constant-image gradient test and the test of composing with a zero flow. In `gpu/tests.rs`, seven tests that compare the GPU with the CPU ran both sides on the CPU, since the presets' `gpu_min_pixels` is above the size of every level they solve; they now run on the GPU, with limits on the median difference and on the share of pixels over 0.1 px, and three tests of identical images, which zero flow passed, are removed. Each new test was seen to fail with the code it guards broken. Branch `fix-1220-34-flow-tests-can-fail`._

**State the precision of the flow kernels**
- Location: `crates/sfmtool-core/src/features/optical_flow/dis.rs:257-289,406-443`, `variational.rs:98-131`, `interp.rs:97-129`; the `mod.rs` module doc; `specs/core/features/optical-flow.md`.
- Problem: every kernel is `f32` (values in [0, 1], flow in pixels), which the sums support (the Hessian and residual sums run over at most `patch_size²` = 144 terms for `high_quality`, a relative bound of about 9·10⁻⁶; densify's weight sums over at most 144 overlapping patches), and the GPU shaders fix `f32` too, but no doc or spec gives the reason. [Numeric precision is the smallest the use justifies](../specs/STANDARDS.md#numeric-precision-is-the-smallest-the-use-justifies). Separately, `optical-flow.md:388` says the SSE2 path does "Hessian accumulation", where it accumulates the residual products and the Hessian is scalar (`dis.rs:269-287`), and `variational.rs:673` says "row indices".
- Proposed fix: one precision paragraph in the `mod.rs` module doc with these bounds; correct the spec sentence; "row indexes".
- Effort: low.
- Risk: low.

Not flagged, read in full on 2026-12-21: 13 of 13 license headers; largest file `variational.rs` (766 lines, one concern); longest functions `compute_optical_flow_timed` (222 lines, the GPU/CPU split, which the merge above shortens), `variational_refine` (157), `refine_flow_at_level_inner` (142). `OpticalFlowError` has a hand-written `Display` with 9 lowercase messages; `resolve_scales` checks every field, and zero sizes, zero iterations and NaN weights return errors (`tests.rs:223-364`); empty images return `PatchLargerThanImage`. The SSE2 paths are bounds-guarded. No medians or quantiles outside tests, no rayon float reduction whose order varies. The "matcher grey" names follow the glossary. `optical_flow/mod.rs` is a `mod.rs` and `DisFlowParams` a `*Params`, both under the carried "Convert the remaining `mod.rs` files and rename the settings structs". No test writes files; inputs are at most 128 × 128.

### `crates/sfmtool-core/src/features (rest)` (read in full)

All 8 files (3,947 lines) of `crates/sfmtool-core/src/features/` outside its other units were read in full: `mod.rs` and `cluster_match/` (`mod.rs`, `tests.rs`, `covisibility.rs` and its `selection.rs`, `displacement.rs`, `prof.rs` and `tests.rs`), with the bindings in `crates/sfmtool-py/src/matching/covisibility.rs`, `matching/cluster.rs` and `geometry/pose_verification.rs` and the covisibility and cluster-matching specs where a finding needed them.

**Return errors or `None` for out-of-range image indexes in the covisibility queries, and bound `num_images` in `DisplacementNeighborhood::from_arrays`**
- Location: `crates/sfmtool-core/src/features/cluster_match/covisibility.rs:469-472` (`count`), `:476-480` (`row`), `:485-497` (`rank_by_covisibility`), `:548-558` (`next_seed_image_group`, an `assert_eq!` on the `excluded` length), `:78` (`TooManyImages`' `Display`); `covisibility/selection.rs:127-135` (`reach`); `covisibility/displacement.rs:334,344,352,367,397,404` (`pair_magnitude`, `pair_vector`, `neighbors_magnitude`, `neighbors_vector`, `nearest`, `farthest`, through the private `entry` and `row` asserts at `:311-329`), `:446-501` (`from_arrays`) and `:255` (`from_sorted_pairs`); the binding-only checks at `crates/sfmtool-py/src/matching/covisibility.rs:116-125,414-423,435-454` and `crates/sfmtool-py/src/geometry/pose_verification.rs:68-88`; the spec sentence `specs/core/features/covisibility-selection.md:147`.
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
  - 11 public functions panic on an image index at or past `num_images`; each says so in prose ("Panics if…"), none has a `# Panics` heading, and for 6 of them the check exists only in the binding, so a Rust caller reaches the panic.
  - `from_arrays` checks each pair's indexes against `num_images` but never bounds `num_images`: with empty arrays and `num_images = usize::MAX`, `vec![0usize; num_images + 1]` overflows (a panic in a debug build; in release an empty vector and a panic at `:261`), and a value such as `1 << 40` aborts on allocation. `from_clusters` returns `TooManyImages` above `MAX_DENSE_IMAGES` for this case.
  - `TooManyImages`' message computes `4 * num_images * num_images`, which overflows past about 2³¹ images.
  - The binding's refusal of a non-finite `tau` in `thin` is a check only the binding makes; core returns `[first]` for NaN.
  - `covisibility-selection.md:147` says "(where Rust panics)", a spec describing the breach.
- Proposed fix: following the `PointSet` lookups of #1795, `count` and `row` return `Option`, `pair_magnitude` / `pair_vector` return `None` past range, `neighbors_*` yield nothing or return `Option`; `rank_by_covisibility`, `reach`, `nearest`, `farthest` and `next_seed_image_group` return `Result<_, CovisibilityError>` with the existing `ImageIndexOutOfRange` and a mask-length variant; `from_arrays` returns `TooManyImages` above `MAX_DENSE_IMAGES`; the `Display` computes its figure in `u128`; the bindings drop their copies and map with `value_err`; delete the spec sentence. Core callers `most_correspondences_first.rs:408` and `batch_resection.rs:527` gain a `?` or a stated `expect`.
- Effort: low to medium.
- Risk: low.

> _Status (2026-12-22): **Done** — `count` and `row` return `None` past the images, and the other queries return `CovisibilityError`: `ImageIndexOutOfRange`, `ExcludedMaskLength` for the seed-group mask, and `NonFiniteTau` for `thin`. `pair_magnitude`, `pair_vector` and the `neighbors_*` walks return a `Result` rather than the proposed `None`, so that the bindings raise their `ValueError` without a check of their own. `from_arrays` refuses more than `MAX_NEIGHBORHOOD_IMAGES` before it allocates; that bound is `MAX_RESECTION_IMAGES` (2²³) rather than `MAX_DENSE_IMAGES`, because the reload is sparse and `verify_poses` accepts image indexes above the dense bound. The message's size is computed in `u128`. Also fixed: `from_matches` could panic on a position array with fewer than two columns in a non-contiguous layout. The bindings' copies of the checks and the spec sentence are removed. Branch `fix-1220-20-covisibility-index-errors`._

**Share the cluster-array validation and the CSR check**
- Location: the four-check block (CSR, mask, positions, image range, about 30 lines) at `crates/sfmtool-core/src/features/cluster_match/covisibility.rs:266-298` and `covisibility/displacement.rs:163-196`; the span-dedupe pass at `covisibility.rs:314-328` and `displacement.rs:202-216`; the `u32` CSR test inline at `cluster_match/mod.rs:366-369,591-594`, `covisibility.rs:270-273`, `displacement.rs:164-167`; the existing private helpers `geometry/focal_vote.rs:731` (`valid_csr`) and `:716` (`contiguous`, already imported by `covisibility.rs:25`), and `analysis/adjacency_surfel_normals.rs:254` (`check_csr`).
- Problem: a positioned build validates the same arrays twice and dedupes each span twice, and the two copies already order their `TooManyImages` check differently. The CSR test is written in 7 non-test places across core and py (also `focal_vote.rs:736`, `cluster_refine.rs:1618`, `crates/sfmtool-py/src/matching/cluster.rs:614`), beside a named helper nothing outside its file calls. The py side is in the carried "Use `read_rows` and one CSR check across the analysis bindings".
- Proposed fix: one private `validate_cluster_arrays` in `covisibility.rs` both constructors call, `from_clusters_with_positions` validating once and passing validated slices to an inner builder; `valid_csr` and `contiguous` moved out of `focal_vote` to a shared `pub(crate)` home and called at the four sites.
- Effort: low.
- Risk: low — the error variants and messages stay; check which error the tests pin first.

**Use the shared descriptor distance in `clusters_to_pair_matches`, and test against an independent value**
- Location: `crates/sfmtool-core/src/features/cluster_match/mod.rs:197-204` (`l2_distance`); the shared `feature_match/descriptor.rs:34` (`descriptor_distance_l2`) and the SIMD `kdforest/distance.rs:207` (`u8_dist_sq`); the tests `cluster_match/tests.rs:169-184,432-442`.
- Problem: `l2_distance` repeats `descriptor_distance_l2` as a scalar loop on a path that computes one distance per member pair (about 9 million on a DinoLedge-sized corpus). The two Rust tests that claim to check "true (non-squared) L2 distances" compute their expected values with `l2_distance` itself, so if it returned the squared distance both would still pass; only the Python test `test_cluster_match_rust_bindings.py:145-148` would catch it. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: delete `l2_distance` and call `(u8_dist_sq(a, b) as f64).sqrt() as f32` on the corpus slice, as `background_floor_clusters` reads it; compute the tests' expected values independently, or pin one hand-computed distance.
- Effort: low.
- Risk: low — identical results, since the integer sum is exact.

**Give `clusters_to_pair_matches` and `background_floor_clusters_from_neighbors` a `&Progress`**
- Location: `crates/sfmtool-core/src/features/cluster_match/mod.rs:569` (`clusters_to_pair_matches`), `:396` (`background_floor_clusters_from_neighbors`), `:336` (the lazy matcher's clustering stage); the binding `crates/sfmtool-py/src/matching/cluster.rs:293`.
- Problem: both loop over the whole corpus (a parallel radius pass, a sort and a serial seeding loop over every descriptor; an L2 distance for every member pair, then a parallel sort). At the scale the spec cites (9.7 million descriptors, 1.7 million clusters) each plausibly runs past a second, not measured here. `background_floor_clusters` opens a `clustering` phase but cannot pass it down, and the binding takes no `progress`. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: time both with `SFMTOOL_CLUSTER_TIMING` on a large corpus first; if they run past about a second, add `progress: &Progress` counting seeded `descriptor` rows and `cluster` expansions, checking for cancellation between rayon chunks and returning `ClusterMatchError::Cancelled`; pass the `clustering` phase down; `progress=None` on the binding.
- Effort: low to medium.
- Risk: low — three callers change (`pick_images/pilot.rs` and two in the viewer).

> _Status (2026-12-25): **Done** — timed on a synthetic corpus of the spec's size (9.8 million descriptors, 1.7 million clusters, 11 million matches, i9-14900HX), the clustering took 1.2 s and the pair expansion 0.67 s. Both take a `&Progress`: the clustering reports the fraction of rows gathered and the count of `descriptor` rows visited as seeds, and the expansion the count of `clusters` and the fraction of the matches sorted and grouped. A cancel in either returns `ClusterMatchError::Cancelled`, and `background_floor_clusters_lazy` returns the new `LazyClusterError::Cancelled` for a cancel in its join or its clustering, which are now the phases `neighbour search` and `clustering`. The buffer fill and the two sorts, which no cancel could stop, are replaced by zeroed buffers, a counting sort and a sort in blocks, with the same results bit for bit and in less time. The `clusters_to_pair_matches` binding takes `progress`, and `sfm match`, `sfm to-colmap-db`, `sfm solve` from a `.matches` file and `sfm inspect` print its counts every 5 s. `background_floor_clusters_kdf` still takes none, as the finding on whole-file I/O and the solver entry points says. Branch `fix-1220-30-cluster-match-progress`._

**Move the cluster matcher's `SFMTOOL_CLUSTER_TIMING` onto `crate::profiling`** (low priority)
- Location: `crates/sfmtool-core/src/features/cluster_match/mod.rs:37-44` and the `eprintln!`s at `:262-268,532-542,661-668`; `specs/core/features/track-cluster-matching.md:528`.
- Problem: the module has its own environment gate and print format, while its child `covisibility/prof.rs` and six other `prof` modules use the shared `SFMTOOL_PROFILE` gate and `Phase` timers (`specs/core/README.md` § "Phase timing with `SFMTOOL_PROFILE`"). The doc at `:39-41` says two functions "each print one" line, where `background_floor_clusters` prints two and the `_from_neighbors` and `_lazy` variants print one too.
- Proposed fix: a `cluster_match/prof.rs` with phases `forest_build`, `query`, `radius`, `seed` and `pairs` on `crate::profiling`; remove `CLUSTER_TIMING`; update the spec and the README table.
- Effort: low.
- Risk: low — debug output only.

Not flagged, read in full on 2026-12-21: 8 of 8 license headers; longest function `background_floor_clusters_from_neighbors` (154 lines), then `from_clusters_with_positions` (139) and `clusters_to_pair_matches` (108). The 2026-12-12 fix "Validate `clusters_to_pair_matches`'s clusters in core" holds (`Result<PairMatches, ClusterMatchError>` at `mod.rs:576-610`, tests at `tests.rs:303-412`). The medians fix holds: `selection.rs:99` calls `median_in_place`. `background_floor_clusters` takes a `&Progress` split into three phases, and a test asserts the phase order and a cancel. `features/mod.rs` and `cluster_match/mod.rs` are `mod.rs` files and `BackgroundFloorParams` and `SeedImageGroupParams` `*Params`, all under the carried "Convert the remaining `mod.rs` files and rename the settings structs". 0 `indices`; 21 lowercase `Display` arms; 8 `expect`s and 5 `unwrap`s are internal invariants or guarded. The displacement sums are ordered `f64` running sums over up to millions of terms, with the order documented (`displacement.rs:95-106`). The covisibility build runs a few hundred milliseconds at 10 million observations (`cluster-covisibility.md:103-106`), so it takes no Progress. The comparison oracles `dense_reference` and `hashmap_reference` are independent rebuilds. No test writes files. `features/mod.rs:4` lists four of its five submodules, a doc nit for when it is converted.

## Findings from the mechanical checks

Each finding here comes from a kept hit of a mechanical check, confirmed by reading the hit and the function around it, in units that were not read in full this run. A unit's other code was not read.

**Move the undocumented length asserts of translation averaging and `relax_sphere_points` into error returns**
- Location (check 12): `crates/sfmtool-core/src/geometry/translation_averaging.rs:141-148` (`unpack`, behind `average_translations` and `direction_reading`), `:737-747` (`relative_lengths`), `:896-901` (`orientation_reading`); `crates/sfmtool-core/src/spherical/sphere_points.rs:111` (`relax_sphere_points`); the bindings' checks in `crates/sfmtool-py/src/geometry/translation_averaging.rs`.
- Problem: these public functions `assert_eq!` on the lengths of their caller's slices (and `relax_sphere_points` on a length that is not a multiple of 3) with no `# Panics` section, so the survey under "Panics reachable from Python in the sweep bindings…" never listed them. The bindings make the checks, so validation lives only in the binding, and a Rust caller panics. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: each returns a `Result` with an error enum naming the argument and both lengths; the binding copies go and the errors map with `value_err`.
- Effort: low.
- Risk: low — internal callers gain an `expect` stating why.

> _Status (2026-12-23): **Done** — `average_translations`, `direction_reading`, `relative_lengths` and `orientation_reading` return `TranslationAveragingError`, and `relax_sphere_points`, `random_sphere_points` and `evenly_distributed_sphere_points` return `SpherePointsError`; a wrong length names the array and both lengths. The checks the binding made on edge indexes, unit directions, depths, frames of rays and rounds moved into the core with them, and the binding keeps only the column counts and the `u32` range of an index. A probe through Python found more, fixed too: `n_frames=0`, a huge `n_frames` or `n_edges`, and a huge `n` of sphere points raised `PanicException`; a point index of `2**32` or more was read as another point; a `min_tied` past `i64::MAX` let every edge state a length; and NaN or infinite weights, rays, centres and step sizes gave a result that did not say so. Also refused are negative direction weights, rays that are not unit, and finite weights and lengths too large, too small or too far apart in size for the solve, which could panic in the sort of NaN eigenvalues, return centres that are not finite as solved, or drop the lengths' scale elimination. The bounds are 4096 frames, every pair of them as edges, and 2²⁴ sphere points. The relaxation now queries neighbours one point at a time, so a wide cutoff no longer allocates for all pairs. Branch `fix-1220-22-translation-avg-errors`._

**Leave points at infinity out of `sfm summary`'s position and nearest-neighbour statistics, with a count**
- Location (check 9): `src/sfmtool/analyze/summary.py:774-784` (the X/Y/Z ranges and histograms) and `:812-820` (`KdTree3d(recon.positions).nearest_neighbor_distances()`).
- Problem: both read the `recon.positions` getter, which gives a unit direction for a `w = 0` row. A reconstruction with one point at infinity along `(0, 0, 1)` gets a spurious point one unit from the origin, which moves the ranges and adds a nearest-neighbour distance to it. The function prints `infinity_point_count` elsewhere (`:703`) but does not use it here. [Points at infinity are supported](../specs/STANDARDS.md#points-at-infinity-are-supported).
- Proposed fix: mask with `~recon.point_is_at_infinity` for both blocks and print "(N at infinity left out)"; a test on a reconstruction with one `w = 0` point.
- Effort: low.
- Risk: low — the printed numbers change only for files with points at infinity.

> _Status (2026-12-23): **Done** — the position range and the nearest-neighbour distances of the verbose `sfm inspect` summary are over the finite points, and both headings say how many points at infinity were left out when there are some. With no finite point the range, and with fewer than two the distances, print a sentence instead. Branch `fix-1220-24-summary-infinity-points`._

**Let the convention bindings take one pose or a batch, and delete the Python renames in `colmap/convention.py`**
- Location (check 13): `src/sfmtool/colmap/convention.py:64-196`; the bindings `flip_camera_poses_s`, `poses_colmap_to_canonical`, `poses_canonical_to_colmap`, `relative_poses_conjugate_s`, `world_rotate_w` and `world_rotate_w_inverse` in `sfmtool._sfmtool.geometry`.
- Problem: eight public functions only rename a binding (plural to singular, or to `_batch`) and add an `atleast_2d` / `[0]` reshape; `points_xyzw_rotate_w(_inverse)` slices `[:, :3]` and puts `w` back around a 3-column binding; and `flip_camera_pose_matrix_s` computes `S·R` and `S·t` with a Python `_S`, while the module docstring says the Rust primitives are "the single source of truth for the S/W math". [Logic lives in Rust, not in Python wrappers](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers).
- Proposed fix: the bindings accept `(4,)` / `(3,)` or `(N, 4)` / `(N, 3)` and return the same rank; `xyzw` forms of `world_rotate_w` and a matrix-form flip in Rust; callers import from `sfmtool.geometry`, and the module keeps only the pycolmap `Rigid3d` adapters.
- Effort: medium.
- Risk: low — the round-trip tests cover it.

**Have the patch keypoint bindings read stored references and keypoints from the reconstruction**
- Location (check 13): `src/sfmtool/_patch_compaction.py:78-123` (`stored_reference_images`, `reference_images_by_point`, `stored_keypoints_by_point`); callers `src/sfmtool/_embed_patches.py:210,712`, `xform/_localize_keypoints.py:163-164`, `xform/_refine_keypoints.py:147,228`; binding `crates/sfmtool-py/src/patches/args.rs:150-165`.
- Problem: the three helpers rebuild the observation CSR offsets in numpy, map `reference_observations` to images (core has `PointSet::reference_observation_row`) and slice `keypoints_xy` per track, then convert to `dict[int, …]` only to pass to `PatchCloud.localize_keypoints` / `refine_keypoints`, which already derive track keypoints from a reconstruction (`track_keypoints_from_reconstruction`). [Logic lives in Rust, not in Python wrappers](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers).
- Proposed fix: the bindings take `reference_images="stored"` and `patch_keypoints="stored"`, resolved in Rust; a `SfmrReconstruction.reference_observation_images` getter for the comparison at `_refine_keypoints.py:228`; delete the three helpers. Do it with the carried "Resolve patch views and keypoints in one place for the four kernel bindings".
- Effort: medium.
- Risk: low — the same arrays, built in Rust.

**Drop the re-checks in `resample_atlas_to_equirect`**
- Location (check 13): `src/sfmtool/rig/spherical_tile.py:69-79`; binding `crates/sfmtool-py/src/spherical/tile_rig.rs:322-334,408`.
- Problem: the Python function, a root `_LAZY_NAMES` entry, re-checks `k >= 1`, the atlas shape and its dtype, which `SphericalTileRig.resample_atlas` already checks, and turns the binding's `TypeError` for a dtype into `ValueError`. [Logic lives in Rust, not in Python wrappers](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers). (`_image_load.flow_gray`, which rounds `gray_from_rgb`'s float result back to `uint8` for flow bindings that divide by 255 again, is minor and belongs with a later binding change.)
- Proposed fix: delete the three checks, or bind `resample_atlas_to_equirect(rig, atlas, width, height, rotation=None, k=1)` in Rust and drop the Python module from `_LAZY_NAMES`.
- Effort: low.
- Risk: low.

**Wait on the pick-images worker pool with a timeout in its tests**
- Location (check 20): `crates/sfmtool-core/src/analysis/pick_images/source/tests.rs:341` (`a_panic_in_a_job_is_an_error_not_a_hang`), `:283,:292` (`a_wait_goes_ahead_of_prefetched_frames_and_a_prefetch_replaces_the_last`), and the untimed waits on a real `ExtractingSource` at `:76, :88, :111, :130, :142, :164, :217, :220, :416`.
- Problem: `WorkerPool::wait` blocks until workers report the requested frames. If a worker's `catch_unwind` were removed, or its panicked slot never marked, `a_panic_in_a_job_is_an_error_not_a_hang` would hang the suite rather than fail, though that regression is the one the test is named for. The sibling `a_cancelled_wait_stops_the_workers_promptly` (`:298-327`) already waits on its own thread with a 5 s `recv_timeout`. [Tests cost what their assertions need](../specs/STANDARDS.md#tests-cost-what-their-assertions-need): "A test of such code that waits with no timeout is a finding, whatever its time."
- Proposed fix: a test helper `wait_within(pool, requests, timeout)` that moves the pool onto a spawned thread and returns `(result, pool)` over a channel, failing with "the wait did not return within N s" when `recv_timeout` expires; used at every site above. No case or assertion changes.
- Effort: low.
- Risk: low — the pool is already moved into a thread by the sibling test.
> _Status (2026-12-22): **Done** — every `wait` and `finish` on a source with workers, and its drop, runs on a thread of its own through the test helper `TimedSource`, and fails naming the call when it has not returned within 60 s. `workers_stopped_as_they_start_all_stop`, which uses the pool directly, keeps its own time limit, now 60 s too. The loops that waited for the workers with a limit now fail at the limit instead of going on. The two waits in `the_read_only_source_names_a_missing_file` stay as they were: a `ReadOnlySource` has no workers and only checks that files exist, branch `fix-1220-33-pick-images-test-waits`._

**Use `f32` for the member-coherence ZNCC dots, or state why `f64`, and state the reason for the subpixel Jacobian's `f64`**
- Location (check 19): `crates/sfmtool-core/src/patch/member_coherence/matrix.rs:461` (`fill_scale`) and `:719` (`fill_blur_matched`); `crates/sfmtool-core/src/patch/keypoint_subpixel/kernels/score.rs:102-111` (`view_jacobian_impl`).
- Problem: in `matrix.rs` each channel of the z-normalized `f32` columns has unit norm over the support, and their products are summed as `(x as f64) * (y as f64)` with no stated reason; by Cauchy–Schwarz one running `f32` sum of n terms is off by at most n·2⁻²⁴ (2.4·10⁻⁴ at a 64² support, about 8·10⁻⁶ summed row by row), where the ZNCC is compared against thresholds at two to three digits. In `score.rs` the moments are rightly `f64` (`znorm.rs:211` states the cancellation), but the per-pixel derivative buffers `dzu` / `dzv` and the 2 × 2 normal-equation sums are `f64` with no stated reason while their inputs are `f32`; this site has no bound or measurement yet, so it is unconfirmed. [Numeric precision is the smallest the use justifies](../specs/STANDARDS.md#numeric-precision-is-the-smallest-the-use-justifies).
- Proposed fix: compute the `matrix.rs` tables with row-blocked `f32` dots and compare with the `f64` tables on the member-coherence fixtures, as `fix-1214b-22` did for `support.rs`; switch if the largest difference is under about 10⁻⁵, otherwise state the measured reason at the accumulator. Measure the Gauss–Newton step with `f32` `dzu` / `dzv` and store them as `f32` if it agrees, or state why they are `f64`.
- Effort: low.
- Risk: low — table values move in their last digits, so pinned fingerprints may need recording again.

**Share the colour calibration's render driver between `calibrate` and `calibrate_images`**
- Location (check 3): `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs:880-1060` and `calibrate_images.rs:350-600`.
- Problem: 27 shared long lines. Both have the same entry setup (the `ViewCount` check, `PatchCloud::from_stored_patch_frames`, `NoInlineKeypoints`, the `render tiles` phase and its note) and the same parallel `render_points` driver over `(patch, point)` with a cancel check, a `PatchCounter`, the `RenderedPoint` fold and the texel counters, differing only in the per-point closure and the output type. Both were written in December 2026.
- Proposed fix: one `pub(super)` generic `render_points<T>(cloud, recon, …, render_one)` and a shared preamble returning the cloud, called by both.
- Effort: low.
- Risk: low — pin the calibration fixtures before and after.

**Check the format version window once, in `sfmtool-archive-io`**
- Location (check 4): `check_version` at `crates/sfmtool-camrig-format/src/read.rs:20`, `sfmtool-matches-format/src/read.rs:37`, `sfmtool-sfmr-format/src/read.rs:43`, `sfmtool-sift-format/src/read.rs:68`.
- Problem: the same rule with the same six-line doc is written four times: below the oldest read version gives `VersionNoLongerRead`; 0 or newer than the current version gives "unsupported … (this build reads versions A to B)". Only the error type and the format name differ, and nothing ties the copies together. The rule is the one [A file format changes version only as format-versions.md says](../specs/STANDARDS.md#a-file-format-changes-version-only-as-format-versionsmd-says) depends on.
- Proposed fix: `sfmtool_archive_io::check_read_version(version, oldest, current) -> Result<(), VersionRefusal>`, each crate mapping `NoLongerRead` / `Unsupported` into its own error. The `.kdf` reader's check can call it too.
- Effort: low.
- Risk: low — the message text is pinned by tests.

> _Status (2026-12-26): **Done** — `sfmtool_archive_io::check_read_version` makes the comparison for all six formats: the four `check_version` functions, the fifth copy in `CamRigMetadata::validate`, and the `.kdf` and `.sfmr-patch.json` readers. The two bounds are const parameters, so an oldest version of 0 or above the current one does not compile. The two messages that `.sfmr`, `.matches`, `.sift` and `.camrig` share are written once beside it, with their text unchanged. A version of 2^32 or more is now named as the file gives it by those four, which said 4294967295, and `.sfmr-patch.json` refuses it as unsupported, not as a JSON error; its JSON error for a `version` that is not an unsigned integer now says "expected u64", not "expected u32". Branch `fix-1220-39-format-version-window`._

**Decide one layout for a module's extra test files**
- Location (check 5): 26 `<topic>_tests.rs` files (8 on 2026-11-13), for example the five declared at `crates/sfmtool-core/src/patch.rs:30-40` and at `camera/photograph_cache.rs:2282-2294`, against 16 modules with a `tests/<topic>.rs` directory (93 files, for example `bench/tests/`); 343 plain `tests.rs` files.
- Problem: two forms for one thing, both growing, and the `_tests.rs` form holds every such file added since 2026-11-11, so the newer files hold the minority. The bench mixes both (`bench/nearby/region_read_tests.rs` beside `bench/tests/region_reads.rs`). Neither the glossary nor STANDARDS.md has ruled.
- Proposed fix: decide and record it in STANDARDS.md beside the module-file rule. For `tests/<topic>.rs`: it matches the `foo.rs`-beside-`foo/` rule and keeps a module's directory listing short. For `<topic>_tests.rs`: it sorts beside its subject. Then move the minority.
- Effort: low to decide, medium to move.
- Risk: low.

**Name the demo scene's angle limit `max_viewing_angle_deg`**
- Location (check 8): `crates/sfmtool-core/src/reconstruction/data/demo_scene.rs:71,87,159-161` (a `pub` field), `crates/sfmtool-py/src/reconstruction/demo_scene.rs:129,145` (a Python keyword), their tests; the module `crates/sfmtool-core/src/patch/normal_refine/obliquity.rs`, which defines `viewing_angle`.
- Problem: the glossary's "viewing angle" entry retires *obliquity* (ruling of 2026-10-31); this public field and keyword were added on 2026-11-22. `obliquity` appears on 50 lines in 17 files. The CLI flag `--max-obliquity-deg` is in the carried "Use one name per CLI setting across sibling commands".
- Proposed fix: rename the field and keyword to `max_viewing_angle_deg` and the module to `viewing_angle.rs`.
- Effort: low.
- Risk: low — the Python keyword is public, but only tests call it.

**Rename the growth loop's private helpers off the retired step names**
- Location (check 8): `crates/sfmtool-core/src/geometry/reconstruction_growth.rs:436` (`next_best_view_counts`), `:459` (`image_inlier_fraction`), `:1321` (`run_grow_ba`).
- Problem: the glossary's "growth steps" and "adjustment step" entries retire these names; they are thin private wrappers over `count_finite_point_observations` and `inlier_fraction_within` and the point-subset adjustment.
- Proposed fix: name each after the step it wraps (for example `unposed_finite_observation_counts`, `image_pose_inlier_fraction`, `adjust_point_subset`).
- Effort: low.
- Risk: low — private names.

**Remove the documented exceptions check 15 found this run**
- Location and fix (check 15), one per hit:
  - `specs/core/bench/editable-track.md:4133`: the Python `pin_verdict` / `unpin_verdict` (`crates/sfmtool-py/src/bench.rs:1173,1207`) depart from "carry the Rust step's name" (`pin_verdicts`). Rename the bindings to `pin_verdicts` / `unpin_verdicts` and delete the sentence.
  - `crates/sfm-explorer/src/intrinsics_detail/parameters.rs:11`: the table exists to be compared with `sfm inspect`, yet prints `bspline_coeff_count` as an integer and `bspline_theta_max` in degrees, where `analyze/summary.py:739` prints every value with `.6f` in radians. Give both one formatting rule, for example a bound core `format_camera_parameter`.
  - `specs/core/patch/cluster-patches.md:272`: the clusters source defaults to `ClusterMembers::Any` against the consumers' kept-only rule. **Needs decision**: default to `Kept`, or restate the rule as "each consumer states its member policy".
  - `specs/gui/architecture.md:307`: the code is right; restate the colour-space rule as "a layer holds the values of whoever composites it (linear for wgpu, encoded for egui)".
  - `specs/formats/sfmr-file-format.md:3183`: the code is right; restate the reference rule as "the reference names the observation the bitmap was rendered from", which covers the aligning writer.
- Problem: 99 raw hits (AGENTS.md 1, specs 45, Rust docs 50, Python 3), about 30 of them "exception" in the Python-error sense; these 5 are exceptions to a convention. [A convention has no documented exceptions](../specs/STANDARDS.md#a-convention-has-no-documented-exceptions).
- Effort: low each.
- Risk: medium for the `pin_verdicts` rename (a public Python name), low otherwise.

**Share the new test fixtures the duplicate scan found**
- Location and fix (check 3), low priority:
  - `tests/rust_bindings/geometry/test_bundle_adjust_point_subset_rust_bindings.py` and `…_at_focals_rust_bindings.py`: 51 shared lines (`_Scene`, `_ref_triangulate`, `_ref_ba_selection`). Move them to shared helpers in `tests/rust_bindings/geometry/`.
  - Core `reconstruction_growth/point_subset_adjustment{,_at_focals}/tests.rs`: 22 lines.
  - `crates/sfmtool-core/src/bench/nearby/region_read_tests.rs` and `bench/tests/region_reads.rs`: 21 lines (`assert_same_text`, `without_pixels`, the pool harness). Move the harness to `bench/tests/scene.rs`, which the nearby file already imports.
  - `rewrite_as_version_16_without_keypoints`, written in both `crates/sfm-explorer/src/test_support.rs:571` and `crates/sfmtool-core/src/reconstruction/data/demo.rs:299`: one copy, behind a core `test-support` feature.
- Effort: low.
- Risk: low.

**Replace the two `"a tile at a time"` assertions that cannot fail**
- Location (found in a slow-test dive; check 20): `tests/test_strips_photographs.py:176` and `tests/patch/test_cluster_patches.py:544`.
- Problem: both assert `"a tile at a time" not in output`, and that string occurs in no code under `src/` or `crates/`, only in specs, so the assertion passes whatever the command prints. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: assert against the line the code does print for a photograph read a tile at a time (or its absence by that text), so a change that reads tile by tile fails the test.
- Effort: low.
- Risk: low.

> _Status (2026-12-26): **Done** — both tests assert ` whole decodes, 0 mipmaps made` in the line the command prints. A photograph read a tile at a time has its mipmap made first, since neither test's workspace holds one, and each assertion fails when the test is given photographs over the 1536 px threshold, branch `fix-1220-38-strips-cache-test`._

**Return `None` for a tree index past the forest in `KdfFile::chunk_count` and `tree_node_count`**
- Location (found in a test-coverage gap read; check 12): `crates/sfmtool-kdf-format/src/read.rs:645` (`chunk_count`), `:781` (`tree_node_count`).
- Problem: both index `metadata.trees[tree]` directly, so a public call with an out-of-range tree panics; `root()` beside them returns `Option`. Today's callers in `sfmtool-core` (`persistent.rs`) pass an index in range. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: return `Option` or `Result`, as `root()` does.
- Effort: low.
- Risk: low.

> _Status (2026-12-23): **Done** — `KdfFile::chunk_count` and `tree_node_count` return `Option<usize>`, `None` for a tree index past the forest as `root()` does, with a test of an index equal to the tree count and one far past it. The callers in `persistent.rs` loop below `tree_count()` and `expect` a value. The reader's other public functions that take an index already return an error or `None` for one out of range, branch `fix-1220-23-kdf-tree-index-none`._

## Findings from the slow-test dives

Three Python tests were dived; their figures are in "Slow tests examined". The ranking times come from a full `pixi run test` that shared the machine with other agents' builds and test runs, so they are three to eleven times the tests' times alone, which were taken twice each with `pixi run test -- <node id>` and are given below.

**Extract the seoul_bull SIFT once for the CLI solve tests, and cap its features**
- Location: `tests/test_solve.py:84-142` (`test_solve_incremental`), `:145-185` (`test_solve_global`), `:188-227` (`test_solve_from_matches`), `:230-259` (`_cluster_matches_workspace`, used by two tests), `:390-452` (`test_solve_from_matches_with_range`); `tests/test_camera_config_cli.py:47-85` (`test_solve_uses_camera_config`); `tests/camrig/test_camrig.py` (`test_solve_uses_camrig`); fixtures `tests/conftest.py:449-484` (`isolated_seoul_bull_17_images`) and `:1176-1218` (`seoul_bull_workspace_once`, `seoul_bull_workspace`).
- Problem: `test_solve_incremental` (75.9 s in the loaded suite; 6.9 s and an earlier total of 10.8 s alone) and `test_solve_uses_camera_config` (84.7 s loaded; 10.0 s alone; 24.1 s in the loaded run of 2026-11-13) each run `ws init` and `sift --extract` on the same 17 seoul_bull images at 270 × 480, as do `test_solve_global`, `test_solve_from_matches`, `test_solve_from_matches_with_range`, `_cluster_matches_workspace` and `test_solve_uses_camrig`; two of them also repeat the same `match --exhaustive`. Every step runs at the workspace's default feature count, with no `max_num_features` cap, though no assertion depends on a feature count. The camera-config test asserts only a successful solve whose camera is the `camera_config.json` model (OPENCV, 270 × 480), which needs neither 17 images nor a fresh extraction; the session-scoped `seoul_bull_workspace_once` already holds these images with SIFT extracted and `camera_config.json` at the root. Each test's solve is its own (SIMPLE_RADIAL, OPENCV, a PINHOLE `.camrig`, from a `.matches` file), so the solves stay. [Tests cost what their assertions need](../specs/STANDARDS.md#tests-cost-what-their-assertions-need).
- Proposed fix: one run for several tests: a module-scoped fixture in `test_solve.py` runs `ws init` and `sift --extract` once, keeping their exit-code assertions, and each test gets its own copy, as `seoul_bull_workspace` does; a second holds the `match --exhaustive` `.matches` file for the two from-matches tests. The smallest input: create that workspace with `ws init --max-num-features` at the lowest cap that still lets every test pass (try 1,000 to 2,000, as the dino and seattle_backyard markers cap at 2,500 and 2,000), keeping all 17 images, since `--range 5-12`, its kept-pairs check and the cluster tests depend on the numbering. `test_solve_uses_camera_config` takes `seoul_bull_workspace`, overwrites its root `camera_config.json` with the OPENCV block, and solves 4 to 6 consecutive images with a fixed `--seed`, after confirming the fixture's feature options match `ws init`'s defaults. Every case and assertion stays; add `assert recon.image_count >= 3` to `test_solve_incremental` so a cap set too low shows. The events each input must still produce: the mapper finds an initial pair and writes a model with points; the `.sift` readings loop runs over every registered image; `--range` keeps fewer pairs than the full set and more than none; the solve reads the camera from `camera_config.json` and the writer keeps its model and size.
- Effort: low.
- Risk: low — a cap set too low could make the mapper split the scene; the existing assertions and the added image count would show it.

> _Status (2026-12-26): **Done** — module-scoped fixtures in `tests/test_solve.py` run `ws init` and `sift --extract`, `match --exhaustive`, and the cluster recipe's front half once each, with their exit-code assertions, and each of the six tests works in its own copy. The incremental, global and two exhaustive-matches tests use a cap of 1500 features, at which 15 repeats of each solve registered the same number of images every time (7, 17, 7 and 3; 8, 17, 8 and 3 at the default cap). The two cluster tests keep the default cap: at 1500 the derived-pairs solve split into two models in 7 of 15 repeats, at the default in none. Extraction takes under a second here, so `test_solve_uses_camera_config` and `test_solve_uses_camrig` keep their own `ws init` and `sift --extract` rather than taking a shared workspace, and solve the first five images with `--seed 42`; all five registered in each of 12 repeats. The incremental, camera-config and camrig tests assert at least 3 registered images. Best of 3 alone, setup included, on a loaded machine: incremental 10.2 s to 5.3 s, global 5.3 s to 3.3 s, from matches 8.9 s to 6.0 s, with range 8.0 s to 4.0 s, derived clusters 12.8 s to 9.3 s, bare clusters 2.3 s to 1.3 s, camera config 12.2 s to 2.8 s, camrig 9.2 s to 2.7 s, branch `fix-1220-37-solve-tests-sift-once`._

**Make the photograph-cache test of compare --strips evict with a larger budget and skip the overview's NCC pool**
- Location: `tests/test_strips_photographs.py:145-176` (`test_compare_strips_say_when_they_decode_photographs_again`); the code path `src/sfmtool/strips/_compare.py:103,150-166,389-393` and `src/sfmtool/strips/_solve.py:198-237`.
- Problem: 97.1 s in the loaded suite; 14.9 s and 14.3 s alone (call phase), plus a 3.3 s setup. The assertions depend on three events: all 34 in-core photographs of the two workspaces are read, at least one is decoded whole again after eviction, and no tile-at-a-time line is printed. The run does much more: `--strips-num 1` still gives `per = max(2, num // 8) = 2`, about 17 overview rows, and NCC scoring of the whole candidate pool (two strips per candidate, up to about 340 candidates, up to 8 views per strip), all under a 4 MB photograph-cache budget that holds about half the tiles, so a large share of those reads decode a whole photograph again. [Tests cost what their assertions need](../specs/STANDARDS.md#tests-cost-what-their-assertions-need).
- Proposed fix: the smallest input that exercises the behaviour: pass `--strips-rank distance`, which with `--strips-num 1` renders one row and scores no pool (the pool stays covered by `test_compare_strips_read_through_one_cache_as_the_arrays_render`, and this test asserts nothing about overview rows); and raise `SFM_EXPLORER_PHOTOGRAPH_CACHE_MB` to the largest whole number of MB still below the 34 photographs' tile bytes, so fewer reads evict, updating the comment at line 160. Keep the refinement on and both 17-image workspaces, which make `in_core == 34`, and every assertion, its literal 34 included; the re-decode line itself proves the eviction still happens. Time both changes alone before committing; if `--strips-rank distance` is judged to narrow the test, the budget change alone still applies. The dead assertion beside them is the separate finding "Replace the two `"a tile at a time"` assertions that cannot fail".
- Effort: low.
- Risk: low — a budget set too high evicts nothing and fails the first assertion rather than passing.

> _Status (2026-12-26): **Done** — the test passes `--strips-rank distance`, which renders one row and scores no pool, and lowers the budget to 1 MB rather than raising it. With one row, the proposed 17 MB evicts tiles that nothing reads again: the run decodes 34 photographs once each and does not print that it decoded any again. At 1 MB the cache holds two full-resolution tiles of 393,312 bytes, and the row's two strips read at least six, one for each of at least three photographs in each workspace, so at least four decodes are repeated in whatever order the photographs were read before; the run decodes 102 times with 1, 3, 4 and 32 threads. The test's call took 1.35 s rather than 6.3 s alone. The pool's reads through the cache stay covered by `test_compare_strips_read_through_one_cache_as_the_arrays_render`, which fails when they bypass it, branch `fix-1220-38-strips-cache-test`._

## Findings from the test-coverage gaps

Three files were read, chosen by missed lines from Codecov's report of `c91a6de7`; their figures are in "Test-coverage gaps examined".

**Test the Scene panel's requests as the dock applies them**
- Location: `crates/sfm-explorer/src/dock.rs:1475-1638,1665-1723` (`apply_scene_graph_response`, `bench_label_at`), `:1726-1732,1746-1786,1795` (`apply_image_menu_action`: Resect, Add to Tracks, Move Camera and Delete's refusal), `:1815-1829` (`zoom_to_fit`), `:716-752` (`look_through`), `:2063,2066` (`compute_hover_track_images`). The file is at 65.63% of 1,353 lines, 465 missed.
- Problem: almost no branch of the router that turns a Scene panel response into a step has a test: the selection order (a finer selection in the same frame must win), solo, zoom to a node or a camera (the "Framed …" row and the G4 `FIT_LOCK_REFUSAL` row while a camera is held), reset and bake transform, sort by name (the camera view follows its photograph), the worker starters, Close (a busy node gets a failed row, a dirty one asks `close_prompt`, a clean one is closed and its caches dropped), discarding a bench item by position, clearing the bench and deleting a measurement. `look_through` from the Image Browser, Scene and Intrinsics never runs (entering camera view, switching with animation, ending a held camera first), and nothing checks that a hovered point equal to the selected point, or in another node, lights nothing. A wrong field wired to a wrong step passes every test. `dock/tests.rs` already tests the same routing for Delete Image and Measurement View. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: tests in `dock/tests.rs` with `with_tabs`, `demo_node()` and `SceneGraphResponse { .., ..Default::default() }`: `select_recon` and `select_image` in one response leave the image selected; `close_node` on a clean node removes it, after an edit asks `close_prompt`, and with a background task running writes the busy row; `zoom_to_node` logs `Framed <label>`, and after `camera_lock::enter` logs `FIT_LOCK_REFUSAL` and leaves the camera where it was; `sort_images_by_name` in camera view keeps the same photograph in view; `discard_bench_item` at position 0 removes that item; `ImageMenuAction::MoveCamera` on a posed image holds that image's camera and on an unposed one writes the look-through failed row; `look_through(ui, img2)` ends its transition on img2, and with a held camera ends the hold first; the two empty hover answers against a non-empty control.
- Effort: medium.
- Risk: low — test only; the demo node may need an unposed image.

**Test Track View's and Measurement View's remaining requests as the dock applies them**
- Location: `crates/sfm-explorer/src/dock.rs:427-566` (`apply_track_edit_response`), `:381-389` (`apply_bench_gesture`), `:406-409` (a refused patch gesture), `:1365,1370,1383` (`apply_viewed_response`), `:1142-1297` (Measurement View's requests and `apply_measurement_gesture`).
- Problem: of Track View's Edited-mode requests only Duplicate in Surface Tiling Mode, the Surface Tiling stop and the hover are tested; discard and rename (with its failed row), verdicts and pins, thresholds, accept walk, set reference, pick row and split, fit, stage, normal, the two searches, commit (where `changed == false` keeps the caches and a new version calls `forget_recon`), the 3D bench mark Ctrl-click (G12 `SelectRow`), a refused handle drag and Viewed mode's Go to Point and row double-click are not. Measurement View's tests stop at label, distance, switch, endpoint set and stored look-through: selecting a measurement or an item endpoint, the Edit box, Auto-Commit, commit, discard and rename refusals, a refused endpoint switch and every arm of `apply_measurement_gesture` (line click, mark click, double-click, handle drag) have none. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: tests in `dock/tests.rs` with `crate::bench::tests::state()` and `put_on_bench` through `apply_track_edit` (rename focuses the new label, and a clash gives one failed `Kind::Bench` row; `set_verdict` pins the row; `commit` pushes one version; `pick_row` with `Click::Toggle` toggles it; a `SelectRow(1, ..)` bench gesture selects that observation; an out-of-range `Sight` gives one failed row; `request_goto_point` opens Go to Point), and extensions of the `measured_state(Some("m"))` tests (`Select(Stored(m), Click::Select)` then `Click::Toggle` selects and clears; `SelectEndpoint(Item{..}, B, ..)` sets `selected_endpoint`; `LookThrough(Item{..}, A)` ends in camera view on endpoint A's image; a commit with nothing to commit, or a rename to an existing label, writes one failed row).
- Effort: medium.
- Risk: low.

**Split the Image Detail, Image Browser, Track View and Intrinsics response handling into `apply_*_response` functions, and test them**
- Location: `crates/sfm-explorer/src/dock.rs:805-1045` (Image Detail), `:621-701` (Image Browser), `:1075-1104,1329-1344` (Track View), `:1437-1462` (Intrinsics), `:166-169` (`on_close`), `:187-270` (3D Viewer), `:1912-1967` (the toolbar popups and size box).
- Problem: these run only on a field of a panel's own response and are written inline in each `show_*`, so no test can hand them a response, unlike Measurement View and Track View's `apply_viewed_response`. They include Image Detail's menu steps (add a bench observation, Set Endpoint Here, Create Track Here, Find Nearby Tracks, handle drag, mark click), the rule for how many `.sift` features to read, animation prefetch, the browser's playback-switch refusal, the Edit box and recent-item refusals, the camera-model proposal's Apply and Cancel, and the empty states. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: extract `apply_image_detail_response`, `apply_image_browser_response` and `apply_intrinsics_response`, as the two existing ones are, and test in `dock/tests.rs`: `set_endpoint_here` sets the focused item's endpoint; `create_track_here` with no selected image does nothing; `request_camera_switch` on an unposed image in camera view writes one `Kind::View` failed row; a proposal `Cancel` drops the proposal; `TabViewer::on_close` on the Action Log tab closes it and logs the row; the `.sift` read count as a named, tested function.
- Effort: medium.
- Risk: low — the refactor moves code without changing order; check each borrow still fits.

**Test the 3D viewer's modifier and button navigation bindings**
- Location: `crates/sfm-explorer/src/viewer_3d/input.rs:449-517` (`handle_drag`), `:542-631` (`handle_scroll` and the pinch), `:651-713` (`handle_gestures`), `:733-782` (`handle_fly_keys`), `:825-859` (`handle_keyboard`), `:259-260` (`update_bench_drag`), `:75,125,129` (the image and reconstruction steps). The file is at 66.13% of 626 lines, 212 missed.
- Problem: no test exercises the drag table `specs/gui/viewport-navigation.md` documents beyond the plain left-drag orbit and the right drag: fly-locked mouse-look, middle-drag pan, Alt+right push/pull, right-drag field-of-view zoom in camera view, Alt+Shift pan, Ctrl drag, Shift-drag pan and the free-look drag in camera view, nor whether each leaves camera view. The trackpad branch of `handle_scroll` (a `Point`-unit wheel, which Linux and macOS reach) and its nine modifier and camera-view arms, the Alt and camera-view arms of the wheel and the pinch, and `handle_gestures` (compiled everywhere and taking a plain slice, though only Windows DirectManipulation feeds it) have no test. No test presses Home or Shift+Home, `Z` with nothing selected, or the fly keys S, D, A, R, F, Q and the Shift sprint (only W and E are tested), and none drops a bench drag whose handle is refused mid-drag or steps `,` / `.` / `[` / `]` from no selection. The existing `a_right_drag_is_the_zoom_and_puts_no_menu_up` asserts only that no menu opened; under a Windows test build `platform::middle_and_secondary_down` reads button statics that are 0 in a test, so that drag orbits and the test still passes. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: a `#[cfg(test)]` thread-local override for `middle_and_secondary_down` in `platform/mod.rs`, like `TEST_OTHER_BUTTON_DOWN`; `run_frame` in `viewer_3d/tests.rs` takes `RawInput.modifiers` and a `gesture_events` slice; one table-driven drag test and one scroll/pinch/gesture test whose rows (button or event, modifiers, camera view, fly key) each assert the camera equals a `settled()` copy with the expected `ViewportCamera` call applied and whether `camera_view` is still `Some`; the right-drag test asserts `target_distance` changed; tests of Home, Shift+Home and `Z` (with the "Levelled the horizon", "Reset the view" and "Framed <label>" rows and the refusals while a camera is held); a table-driven fly-key test in `hud/tests.rs` asserting the sign of each key's motion and the threefold Shift sprint; the mid-drag refusal and the no-selection steps in `viewer_3d/tests.rs`, `app/tests.rs` and `image_browser/tests.rs`.
- Effort: low to medium.
- Risk: low — tests plus one override that exists only under `cfg(test)`.

**Test the .kdf reader's refusals at open: ZIP layout, limits, digests, frame offsets**
- Location: `crates/sfmtool-kdf-format/src/read.rs:158-181,345-362,407,418,454-492,1754-1770,1809-1811`. The file is at 88.00% of 1,325 lines, 159 missed.
- Problem: no test opens a `.kdf` with an entry that is a directory, a ZIP directory larger than `max_metadata_bytes`, an entry not stored as STORE, a `metadata.json.zst` or storage-row map whose digest does not match, a frame-offset table that does not start at 0, decreases or ends short of the stored entry (for the descriptor or the geometry corpus), an entry larger than its compressed-size limit, an entry that decodes to the wrong length, or a storage row past the end of the map. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail) asks for tests of what a corrupt file reaches.
- Proposed fix: one table-driven test in `crates/sfmtool-kdf-format/src/validation_tests.rs` on `write_tiny_u8` (with one row on `write_sourced` for the geometry offsets), each row a re-zipped copy built with the existing helpers (`add_directory`, re-storing an entry as Deflated, `read_stored` / `replace_decoded` / `write_stored` without a rehash, rewriting `features/block_offsets.*`, `set_u32` with `mutate_rehashed`), asserting the error kind and message from `open_error`; two more rows that only change the options (`max_metadata_bytes: 100`, `max_compressed_bytes: 16`).
- Effort: low.
- Risk: low — test only.

> _Status (2026-12-26): **Done** — three table tests in `validation_tests.rs`, `open_refuses_entries_that_break_a_digest_a_length_or_an_offset_rule`, `open_refuses_a_zip_layout_the_container_does_not_allow` and `open_refuses_what_exceeds_a_byte_limit`, compare the whole message, which names the error's kind, for every case listed. A repeated entry name is two cases: the same bytes twice, already tested, and two names of different bytes that read as one. The tests found one wrong refusal: a frame that decodes to more bytes than its name gives was an `Io` error saying the frame did not decode, and is now a `ShapeMismatch`, as one that decodes to fewer already was; a JSON entry larger than its limit is now a `ResourceLimit`. The refusals no file can reach (the budget subtractions, two overflow checks, the typed-length checks after a length check, a corpus entry missing after the entry-set check) are removed, branch `fix-1220-35-kdf-open-refusal-tests`._

**Test the `.kdf` metadata validation's refusals, and the lazy reads' refusals and digest mismatches**
- Location: `crates/sfmtool-kdf-format/src/read.rs:283-285,1370-1523,1669-1671,1710-1712` (metadata validation and node decoding); `:635,763-769,833,875-877,906-949,994-1029,1069-1076,1142,1191-1221,1251,1289,1296` (lazy reads and `verify_content`).
- Problem: of the metadata checks only the version, scalar type, chunk layout, decoded bytes, SIFT width and target chunk size have tests; no test gives a metric other than `squared_l2`, `dimension: 0`, a wrong node legend, an unknown `feature_source`, a zero block row count, SIFT sources with no workspace, an empty forest with tree data, a root that is not chunk 0 node 0, a chunk with no nodes, a chunk or cached item over its limit, SIFT digests in a generic file, a missing `version`, an internal node with a nonzero `leaf_start` or a chunk whose rows its leaves do not cover. Of the lazy reads, no test calls `resolve_origins` with a feature past the end (`InvalidQuery`, reachable from Python), `descriptor_block_vectors` or `feature_geometry_block` with a block past the end, or `leaf()` on an internal node; `descriptor_block_vectors` returns `InvalidFormat` there where its siblings return `InvalidQuery`. `verify_content` is never shown a section whose digest does not match; the comment of `corruption_in_lazy_descriptor_is_deferred_until_access` (`tests.rs:194`) says `verify` finds that damage by recomputing the digest, while the flipped byte makes the frame fail to decode first, so the digest comparison (line 1029) never runs. [Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail).
- Proposed fix: the metadata cases as rows of `metadata_version_scalar_and_declared_shape_are_checked`, each a `mutate_rehashed` edit asserted with `assert_invalid(open_error(..), msg)`, the limits with `roomy()` and a small limit; an `("internal-leaf-start", …)` row in `malformed_node_references_and_leaf_shapes_reach_their_validators`; out-of-range assertions in `round_trip_descriptor_corpus` and `source_origins_are_lazy_and_keep_requested_order`; a variant of the frame helpers that swaps one valid frame for another of the same length without a rehash, asserting `verify_kdf` returns `(false, ["… <section> hash mismatch"])`; correct the comment at `tests.rs:194`; make `descriptor_block_vectors` return `InvalidQuery`.
- Effort: medium.
- Risk: low.

> _Status (2026-12-26): **Done** — every case listed has a test in `validation_tests.rs` that names the error's kind and message, except SIFT sources with no workspace and SIFT digests in a generic file, which later changes had already tested. `a_section_that_does_not_match_its_digest_is_a_verdict_naming_it` changes a value in each of the four sections an open does not hash, leaving a file that is valid but for its digest, and `verify_kdf` returns `(false, ["integrity mismatch: <section> hash mismatch"])`. A descriptor block, tree chunk or node past the file, and `leaf()` on an internal node, are `InvalidQuery` from every accessor of `KdfFile`, where they were `InvalidFormat`. The whole-file digest comparison in `verify_content` could not fail, since opening the file had compared the fold of the same digests; it is removed with the other lazy-read refusals nothing can reach, branch `fix-1220-35-kdf-open-refusal-tests`._

## Carried findings

Still-open findings of the 2026-11-13 report, with their status lines. A finding whose units were not read this run carries the date of the last deep read of its unit (`never` for a unit no run has read in full); its figures were re-measured at `5632b37d` by the mechanical checks. A finding whose location spans a unit read this run was re-measured by that read, and carries no marker. One open finding of that report is closed by this run's numbers; it is under "Closed since the last snapshot".

### From the units read on 2026-11-13

**Use `read_rows` and one CSR check across the analysis bindings** (carried, last read 2026-11-13)
- Location: row reads in `crates/sfmtool-py/src/analysis/` (`adjacency_surfel_normals.rs`, `observation_adjacency.rs`, `observation_coverage.rs`, `core.rs`, `epipolar.rs`, `triangulation.rs`); CSR checks in `triangulation.rs`, `source_clusters.rs`, `adjacency_surfel_normals.rs`, and a second `csr_offsets` in `crates/sfmtool-py/src/reconstruction/triangulate_points.rs:465`.
- Problem: re-measured 2026-12-21: `read_rows::<W>` is now used by 9 files and 41 calls (was 3 and 11), but it still lives in `geometry/reconstruction_growth.rs:57` rather than in `helpers.rs`, and 25 hand-written `map(|c| [c[0], c[1], ..])` row reads remain in 16 files. The CSR validators are `csr_args::check_starts_nondecreasing` / `check_starts_close` and two `csr_offsets` functions, the second added since 2026-11-13. A camera centre from flat (q, t) is still computed by hand beside `RotQuaternion::camera_center`, and (N, k) outputs are still built three ways.
- Proposed fix: `read_rows` and one generic `csr_offsets` in `helpers.rs`, called everywhere; poses passed to core as `RigidTransform`, or `camera_center` called; outputs built flat with `reshape`.
- Effort: low.
- Risk: low — some error text changes.

**Bridge a `ProgressCounter` to `track_table` and `covered_by_finer`, and give 13 analysis cores a Progress** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-py/src/analysis/track_table.rs:136`, `covered_by_finer.rs:153`; core `fit_point_and_bearing_batch`, `build_frustum_intersection_pairs`, `cell_plane_normals`, `build_observation_adjacency`, `cluster_census` and the other analysis cores that loop over every track or pair.
- Problem: both cores take `&Progress` and loop over every point or row, but the bindings pass `Progress::none()` and take no `progress`, so their `Cancelled` arms map an error that cannot happen. Re-measured 2026-12-21: both bindings unchanged; none of the five core functions named above takes a `Progress`. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: the bindings take `progress=None` and run their core call through `progress::run`, as `pick_images` does; `&Progress` on the analysis cores that loop over a whole reconstruction.
- Effort: medium.
- Risk: low.

> _Status (2026-12-06): **Superseded** in its proposed mechanism — `ProgressCounter` and `py_progress.rs` are removed; a binding takes a `sfmtool.progress.Progress` and runs its core call through `progress::run`, as `pick_images` does ([Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress)), so that is the fix for `track_table` and `covered_by_finer`. Not done otherwise: both bindings still pass `Progress::none()`, and the 13 core functions take no `Progress`, branch `progress-final-step`._

**Rule on the keyword names for one concept across `sfmtool.analysis`** (carried, last read 2026-11-13)
- Location: the sibling bindings of `crates/sfmtool-py/src/analysis/`.
- Problem: public keywords in one module name one concept several ways: per-observation image `track_image_indexes`, `image_indexes`, `image_of_row`, `member_images` / `obs_image`; pixel positions `keypoints_xy`, `positions_xy`, `xy_px`, `xy`, `pixels`, `points1`, `member_positions`; rotations `quaternions_wxyz` / `cam_from_world_wxyz`; translations `translations` / `translations_xyz`. The glossary has no ruling. Not re-counted this run.
- Proposed fix: decide on the argument (for example `track_image_indexes`, matching the reconstruction getter, against `image_of_row`, the row model of the newer kernels), record it in `specs/GLOSSARY.md`, then rename as clean breaks while the callers are mostly tests.
- Effort: medium.
- Risk: high — public keywords; tests and scripts change.

**Have the point-correspondence bindings take the reconstructions** (carried, last read 2026-11-13)
- Location: binding `crates/sfmtool-py/src/analysis/core.rs`; `src/sfmtool/_point_correspondence.py:131` (`_observation_xy_by_image`).
- Problem: `_observation_xy_by_image` splits the track columns per image into a dict, and `_vote_point_correspondences.flatten` concatenates them back into the same columns for the binding. Re-measured 2026-12-21: unchanged; `find_point_correspondences` is still defined three times (the binding, `_point_correspondence`, `merge.correspondences`). [Logic lives in Rust, not in Python wrappers](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers).
- Proposed fix: the bindings take the two `SfmrReconstruction`s and the shared pairs and read the keypoints in Rust; rename the `merge.correspondences` one to `group_point_correspondences`.
- Effort: medium.
- Risk: medium — reading `.sift` keypoints in `sift_files` mode moves into Rust.

**Move the legend code out of `types.rs` and the accessors out of `select.rs`** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-matches-format/src/types.rs:516-600` (the four legend functions), `select.rs:450-499` (four accessors unrelated to selection).
- Problem: `types.rs` holds read and verify logic for the status legend while the parallel cell legend is in `cells.rs`, and `select.rs` holds `member_positions`, `member_affine_shapes`, `cluster_worst_consistency` and `ClusterPatchData::refine_radius`. Re-measured 2026-12-21: both still there. The unit was pulled in by churn this run (2,641 changed lines against 4,699) but did not fit the budget.
- Proposed fix: both legends in `legend.rs`; the accessors beside `shared_image_dims` or in `access.rs`.
- Effort: low.
- Risk: low.

> _Status (2026-11-19): **Partially done** — the `MATCHES_FORMAT_VERSION` doc is cut to the current version and a pointer at the spec's "Format versions" section, and the legends' version constants are gone with the readers of versions 1 to 9; the legend code still sits in `types.rs` and the accessors in `select.rs`, branch `drop-matches-pre10`._

**Derive `Default` for `MatchesContentHash`** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-matches-format/src/write.rs:119`, `select.rs:413` (and a third in `tests.rs:91`).
- Problem: the same all-empty hash is built by hand in each place; re-measured 2026-12-21, unchanged.
- Proposed fix: `#[derive(Default)]` and `MatchesContentHash::default()`.
- Effort: low.
- Risk: low.

**Resolve patch views and keypoints in one place for the four kernel bindings** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-py/src/patches/localize_keypoints.rs`, `refine_keypoints.rs`, `member_coherence.rs`, `select_views.rs`; `views_of` at py `bench.rs:1719`.
- Problem: localize and refine share the override and `point_indexes` mask block, the `patch_keypoints` validation and the result dict (81 identical lines of 30 or more characters by this run's check 4, 43 normalized long lines by check 3); member_coherence and select_views share the patch-view resolution; `Vec<ProjectedImage>` is built by hand at 7 sites in 6 files while `views_of` does it privately; each patch view's stored keypoint is found three ways. Re-measured 2026-12-21: no `resolve_patch_*` helper exists.
- Proposed fix: `resolve_patch_views` and `resolve_patch_keypoints` in `patches/args.rs`; `views_of` moved to `views.rs` as `PosedViews::projected(&PyramidSet)`; a core `patch::stored_keypoints_for_views` in `patch/track_views.rs`, used in all three places. See also the new finding "Have the patch keypoint bindings read stored references and keypoints from the reconstruction", which removes the Python side of the same lookup.
- Effort: medium.
- Risk: low — the error messages are pinned by tests and stay as they are.

**Move the spherical-tile bindings to `sfmtool.spherical`** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-py/src/patches/consensus_atlas.rs`, `photometric_ransac.rs`, registered at `patches/mod.rs:22,26`.
- Problem: both bind `sfmtool_core::spherical::*` and are specified under `specs/core/spherical/`, yet are exported as `sfmtool.patches.*`; `bool_array` (`photometric_ransac.rs:88`) still goes through a u8 view. Re-measured 2026-12-21: unchanged.
- Proposed fix: move both files to `sfmtool-py/src/spherical/` and register them in `sfmtool.spherical` as a clean break, updating the callers; return `PyArray1<bool>` directly; convert `patches/mod.rs` to `patches.rs` in the same change ([A Rust module with submodules is a file beside its directory](../specs/STANDARDS.md#a-rust-module-with-submodules-is-a-file-beside-its-directory)).
- Effort: low.
- Risk: medium — the public import path changes.

**One error type for the bench queries' shared refusals** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-core/src/bench/nearby/find.rs`, `nearby/candidate.rs`, `nearby/far_field.rs`, `bench/track_at_pixel.rs`, `nearby/range.rs`, `nearby/layers.rs`.
- Problem: re-measured 2026-12-21, growing: `NoSuchImage` is now declared in 10 enums (was 6); "is not one of the reconstruction's" appears on 11 lines in 7 files (was 6 lines); `find.rs` has 5 field-by-field `From` impls. No `QueryError` exists.
- Proposed fix: one `bench::QueryError { NoSuchImage, PixelOffImage, InputMismatch }` with a single Display, and a `Query(QueryError)` variant in each enum. Do it together with "Fold the bench error enums".
- Effort: low to medium.
- Risk: low.

**Call the existing `check_query` instead of repeating it in three entry points** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-core/src/bench/nearby/find.rs:753`, `far_field.rs:412`, `track_at_pixel.rs:841`; the helper is `candidate.rs:262`.
- Problem: re-measured 2026-12-21: `check_query` and `steps::on_photograph` are still private, and the three entry points still repeat the input-length loop, the image lookup and the on-photograph test inline.
- Proposed fix: make `steps::on_photograph` public beside `clamp_to_photograph`; move `check_query` to bench level returning `QueryError`, and call it from the three entry points and `evaluate.rs`.
- Effort: low.
- Risk: low — the pixel refusals are pinned by tests and their messages do not change.

**One `image_stem` for the cluster-seed label** (carried, last read 2026-11-13)
- Location: `crates/sfmtool-core/src/bench/track_at_pixel.rs:1003`, `nearby/constellation.rs:167`, `nearby/far_field.rs:913`, viewer `crates/sfm-explorer/src/bench/track_at_pixel.rs:294`.
- Problem: re-measured 2026-12-21: a `pub(crate) image_stem` now exists at `bench/mod.rs:383` with 3 callers, but four copies of the same body remain (was five).
- Proposed fix: make it `pub` and call it from the four remaining places.
- Effort: low.
- Risk: low.

### From the mechanical checks of 2026-11-13

**Give whole-file I/O and the solver entry points a `&Progress`** (carried, last read never)
- Location (check 10): the whole-file `read_*`, `write_*` and `verify_*` of `sfmtool-sfmr-format` (`read_sfmr`, `write_sfmr`, `write_sfmr_with_options`, `verify_sfmr`), `sfmtool-matches-format` (`read_matches`, `write_matches`, `write_clusters_matches`, `verify_matches`) and `sfmtool-colmap` (`read_colmap_binary`, `write_colmap_binary`, `write_colmap_db`, `write_colmap_db_features`, `write_colmap_db_matches`, `read_colmap_db_matches`); 29 binding sites that call a Progress-taking core function with `Progress::none()` and take no `progress` (was 32).
- Problem: re-measured 2026-12-21: 0 of the 14 whole-file functions above take a `&Progress`, and none of the three crates depends on `sfmtool-progress` (only the sift and kdf format crates do). The 29 binding sites are, outside the bench, `SfmrReconstruction.load` (`sfmr_reconstruction.rs:213`), `from_data` (`:259`), `to_embedded_patches` (`:1639`), `drop_repeat_observations` (`:2338`), `EditedReconstruction.prune_covered_observations` (`edited.rs:849`), `build_sift_files` (`sift/files.rs:79`), `write_kdf` (`fileio/kdf.rs:238`), `write_web_export` (`web_export.rs:104`), `background_floor_clusters_kdf` (`matching/cluster.rs:152`), `remap_bilinear` (`flow/warp.rs:328`), `render_view_tile` (`view_tile.rs:189`), `add_image_to_tracks` (`:386`), `clone.rs:1823` and `:2063`, `track_table` and `covered_by_finer`; and 12 in the bench bindings (`bench.rs:1973,1982,2070,2140,2362,2516`, `far_field.rs:128`, `layers.rs:201`, `normal.rs:828,1030`, `patch_read.rs:87`, `refit_points.rs:117`). The `.kdf` reader and verifier are in a findings file the fix-1219 round handles. One bundle-adjust binding site is outside this run's scope. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: `&Progress` on the format crates' whole-file functions; each binding site takes `progress=None` and runs through `progress::run`.
- Effort: high, across crates; best done crate by crate.
- Risk: low — signatures change at every caller.

> _Status (2026-12-06): **Superseded** for the binding half — `ProgressCounter` and `py_progress.rs` are removed; a binding takes a `sfmtool.progress.Progress` through `progress::run` instead ([Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress)). The core and format-crate half is not changed by that, branch `progress-final-step`._

> _Status (2026-12-08): **Partially done** — `grow_reconstruction` takes a `&Progress`, reports its registration phase, the count of posed images and a phase per adjustment, passes the phase to each bundle adjustment and returns `GrowError::Cancelled` when cancelled; its binding takes `progress`. `rotation_init` and the other functions the finding lists are unchanged, branch `growth-primitives`._

> _Status (2026-12-09): **Partially done** — `find_points_at_infinity` takes a `&Progress`, reports the phases `reading keypoints` (with a count of `images` read), `clustering directions` and `deciding tracks`, checks for cancellation before each `.sift` read and between the phases, and returns `ReconstructionError::Cancelled` inside `PointOrBearingError::Reconstruction` when cancelled; its binding takes `progress`. The other functions the finding lists are unchanged, branch `fix-1208-08-find-infinity-tracks-input`._

> _Status (2026-12-10): **Partially done** — `rotation_init` takes a `&Progress`, reports the phases `Rotation edges`, `Rotation averaging`, `Seed baseline`, `Translation growth` and `Finishing adjustment` with counts of pairs, sweeps and posed images, passes its phases to the edge builder, the averaging and the bundle adjustment, and returns `RotationInitError::Cancelled` when cancelled; it returns `RotationInitError` for refused input and `RotationInitOutcome::NotPosed` with a reason when the data gives no core, and caps its point table at 2²⁷ clusters; its binding takes `progress`. The other functions the finding lists are unchanged, branch `rotation-init-errors`._
>
> _Status (2026-12-15): **Partially done** — `background_floor_clusters` takes a `&Progress`, split between the phases `forest build`, `neighbour search` and `clustering`; it passes the build its phase, and `KdForest::search_batch_with_distances_ordered`, its self-join, now takes a `&Progress` too, reports the count of `descriptor` queries answered and returns `Cancelled` when cancelled, which the matcher returns as the new `ClusterMatchError::Cancelled`. `sfm pick-images`' pilot vote passes its own `Progress` down, and the `background_floor_clusters` binding takes `progress`. `refine_cluster_patches` and `refine_cluster_patches_borrowed` already took a `&Progress` in place of the `Option<&AtomicUsize>`, and are cancellable, since PR #1484. Still open: the whole-file `read_*`, `write_*` and `verify_*` of the format crates and `sfmtool-colmap`, and the binding sites that call a Progress-taking core function with `Progress::none()` and take no `progress`, among them `background_floor_clusters_kdf`, branch `fix-1214b-29-background-floor-progress`._
>
> _Status (2026-12-16): **Partially done** — in `sfmtool-sift-format`, `read_sift`, `read_sift_partial`, `read_sift_features`, `read_sift_positions_descriptors`, `write_sift` and `verify_sift` take a `&Progress`, count the archive entries they read or write as `entry` and stop between entries with the new `SiftError::Cancelled`, a cancelled write leaving the previous file as it was; the readers of the metadata, thumbnail, positions and keypoints, which read at most 24 bytes a feature, take none. Their callers in core and the viewer pass their own `Progress` down, silenced where the caller already reports the read, and turn a cancelled read into their own cancellation; the Python `read_sift`, `read_sift_partial`, `write_sift` and `verify_sift` take `progress=None` and raise `InterruptedError` when it is cancelled. The callers that still pass `Progress::none()` are in `reports/2026-12-16-findings-fix-1216-13-sift-format-progress.md`. Still open: the whole-file `read_*`, `write_*` and `verify_*` of `sfmtool-sfmr-format`, `sfmtool-matches-format` and `sfmtool-colmap`, and the binding sites above, branch `fix-1216-13-sift-format-progress`._
>
> _Status (2026-12-19): **Partially done** — the `KdForest` constructor binding, one of the binding sites listed, takes a keyword-only `progress=None` and runs the build through `progress::run`, raising `InterruptedError` when it is cancelled. Still open: the whole-file `read_*`, `write_*` and `verify_*` of `sfmtool-sfmr-format`, `sfmtool-matches-format` and `sfmtool-colmap`, and the other binding sites, branch `fix-1219-09-kdforest-progress`._
>
> _Status (2026-12-23): **Partially done** — `EditedReconstruction.prune_covered_observations`, one of the binding sites listed, is removed; `sfmtool.ops.run`, which runs the op in its place, takes `progress=None` and raises `InterruptedError` when it is cancelled. The other sites are unchanged, branch `op-run-python`._
>
> _Status (2026-12-25): **Partially done** — `sfmtool.bench.search_descriptors`, one of the binding sites listed (`bench.rs:2362`), takes a keyword `progress=None` and runs through `progress::run`, so a cancel and Ctrl+C stop it. The other functions the finding lists are unchanged, branch `fix-1220-52-kdf-query-limits`._
>
> _Status (2026-12-25): **Partially done** — `SfmrReconstruction.from_data` and `drop_repeat_observations`, two of the binding sites listed, take a keyword `progress=None` and run through `progress::run`, so a cancel and Ctrl+C stop them, except while `from_data` scores the reprojection errors, its last step. `sfmtool-sfmr-format` now depends on `sfmtool-progress`, for `compute_depth_statistics`, and its `SfmrError` has a `Cancelled` variant; its whole-file reader, writers and verifier still take no `&Progress`, so a write passes `Progress::none()` to that function. The other functions the finding lists are unchanged, branch `fix-1220-57-depth-stats-progress`._

**Panics reachable from Python in the sweep bindings and from Rust callers of the solvers and writers**
- Location (check 12): the public core functions still documenting or asserting a `# Panics` on caller input, listed under Problem.
- Problem: re-measured 2026-12-21 (non-test; assert / expect / unwrap / panic! / from_row_slice / `# Panics`, comment and doctest lines left out, so compare as a trend): core 110 / 326 / 48 / 7 / 3 / 36 (was 232 / 161 / 65 / 6 / 5 / 86); py 0 / 55 / 4 / 0 / 14 / 0 (was 0 / 48 / 7 / 0 / 29 / 0); sfmr-format 2 / 17 / 18 / 0 / 0 / 1; matches-format 0 / 10 / 0 / 0 / 0 / 0; kdf-format 0 / 26 / 17 / 0 / 0 / 0; sift-format 0 / 1 / 0 / 0 / 0 / 0; camrig-format 0 / 2 / 0 / 0 / 0 / 0; colmap 0 / 0 / 4 / 0 / 0 / 0; sfmr-patch-format 0 / 5 / 0 / 0 / 0 / 0; viewer `cli/` + `mcp/` 1 / 99 / 0 / 1 / 2. The rise in core `expect` is mostly the fix rounds' "state why at the `expect`" pattern. 32 public core functions still carry a `# Panics` section. Fixed since the last line below: `self_similarity` and its overlap, `baseline_direction`, `photograph_cache`, `image_set:183`; `adjusted_fixture` is now `#[cfg(test)]`. Still open: `image_set:267,392`, `intrinsics:1010,1312` and `rolling_shutter:49` (waiting on the 2026-12-09 Needs decision); `thumbnail:45,96`; `tile_rig:472,567,614,739`; `per_tile_source_stack:492,502,513,528,556`; `blur_matched/{assess.rs:117,blur.rs:52,tiles.rs:31,zncc.rs:79}`; `reference_view/agreement.rs:62,137`; `track_views.rs:25,61`; `cluster_refine.rs:1518`; `readings.rs:58`; `edit.rs:712`; `row_map.rs:340` (a precondition, undecided); `sift/gray.rs:422,715`; `optical_flow/image.rs:34,75` (see the `optical_flow` unit read below); `camera/sampler.rs:456`; `spatial.rs:154`; sfmr-format `observation_readings.rs:274`. The `tile_rig`, `per_tile_source_stack`, `gray_from_rgb` and `with_adjustment` bindings check their input, so those are reachable from Rust only. About 9 lines in 5 specs still describe a caller-input panic as the design (`sfmtool-pinhole-kernels.md:214,218,272,510,520`, `spherical-tiles-rig.md:319,341`, `covisibility-selection.md:147`, `point-cloud-index.md:161`, `cluster-patch-refinement.md:220`). New functions this run found are in "Return errors from the `KdForest` constructor and queries instead of asserting" and "Move the undocumented length asserts of translation averaging and `relax_sphere_points` into error returns". [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: return an error from each; update each spec after its code fix.
- Effort: medium per area; high overall.
- Risk: low.

> _Status (2026-11-13): **Partially done** — the bench normal steps and nearby reads refuse an out-of-range image or wrong-sized data with an error instead of panicking, PR #1234. Fixed there:_
>
> - _`grid_plane_normal` and `grown_plane_normal` refuse with `NoView` instead of panicking._
> - _`finite_difference_normal` refuses with `NoView` instead of a misleading `TooFewPieces`._
> - _`render_bitmap_in_place` now returns a `Result`._
> - _`read_patch_along_ray`, `NearbyCandidate::ray_distance` and `GreyImages::get` refuse instead of panicking, and their `# Panics` sections are gone._
> - _`GreyImage::new` and `ImageDescriptors::new` no longer assert._
>
> _A survey made for that PR lists the public functions that still document a `# Panics` on caller input (about 85, almost all in `sfmtool-core`), for working through as separate changes. Line numbers are as of that PR's base:_
>
> - _**An index into views, cloud, points or images out of range:**_
>   - _`patch/` kernels: `keypoint_localize` (709, 824, `reference.rs:177`), `keypoint_subpixel` (739, 896), `member_coherence:551`, `observation_reading:190`, `stored_bitmap` (123, 196, 298), `view_selection:1228`, `spawn:168` (its binding validates) and `pair_sharpness:272`._
>   - _Geometry and reconstruction: `geometry/reprojection:35`, `adjacency_surfel_normals:184`, `point_or_bearing:112`, `feature_match/gather:29`, `reconstruction/thumbnail:297`, `image_set` (183, 268) and `point_set:476`._
>   - _`sfmtool-sfmr-format` `observation_readings:280`._
>   - _Accessors: `ImageU8::get`, `per_tile_source_stack` (474–538) and `tile_rig` (567, 614)._
> - _**Parallel slices of different lengths, or data that does not match its stated size:**_
>   - _`analysis/`: `observation_adjacency` and `observation_coverage`, with `baseline_direction`, `point_correspondence/by_coordinate`, `spatial:154` and `camera/sampler:409`._
>   - _Constructors: `ImageU8::new` (`camera/image.rs:36`), `warp_map:169`, `optical_flow/image:34`, `sift/gray` (422, 715) and `thumbnail` (42, 93)._
>   - _Patch kernels: `blur_matched/*`, `self_similarity` (and `overlap`), `member_coherence` (the matrix and 259, 272, 319), `reference_view` (`agreement`, `track`), `stored_bitmap` (425, 595, 712), `track_views`, `cluster_refine:1342`, `readings:58` and `edit:625`._
>   - _Others: `tile_rig` (471, 735) and `photograph_cache:190` (`levels` 0)._
> - _**Invalid camera values:** `intrinsics` (1009, 1311) and `rolling_shutter:49`._
> - _**A precondition on how the API is called, not on the input itself** (needs a decision on whether each is caller input):_
>   - _`warp_map` (493, 646): a method called before `compute_svd` or `compute_jacobians`._
>   - _`keypoint_localize:527`: the core outside the tile._
>   - _`keypoint_localize:709`: a search buffer that cannot be allocated._
>   - _`row_map:338`: a row with no source._
>   - _`adjusted_fixture:18`._
>
> _Not counted: the `sfm-explorer` items that are not public API (`bg_image_mesh`, `display.rs` `range` and `refit_points.rs:730`)._

> _Status (2026-11-13): **Partially done** — the writer item: `write_sift`, `write_sfmr` and `write_matches` read every caller array through `sfmtool-archive-io`'s `row_major_bytes` / `row_major_elements` and no longer panic on a Fortran-order or strided array (see "Write caller arrays through `as_standard_layout` in the format writers"), branch `hyg-fix-1113-10-writer-standard-layout`. The sweep bindings, `bundle_adjust`, `grow_reconstruction`, `compute_depth_statistics` and the specs remain._

> _Status (2026-11-14): **Partially done** — the remainder the line above names. The six core sweeps (`match_one_way_sweep`, `mutual_best_match_sweep`, `polar_mutual_best_match` and their `_geometric` variants) check their feature arrays and return `MatchImagePairError::FeatureArrayLength`; `match_one_way_sweep` takes `desc_len` rather than guessing it, and the bindings check every matrix, vector and feature-array shape under their argument names and raise `ValueError`. `bundle_adjust` returns `Result<BundleAdjustment, BaInputError>` and refuses, before moving anything, every length, index, camera, adjustment and constraint it used to assert on, plus `trans`, `obs_img` and `obs_pt` it never checked; `PointConstraints::from_arrays` also refuses an empty `ImageMean` reference. `grow_reconstruction` returns `Result<_, GrowInputError>`; `compute_depth_statistics` refuses index arrays of different lengths and indexes past the poses or points. The internal callers (`rotation_init`, the growth's adjustments, the reconstruction-level adjustment) build valid input and state why at their `expect`. `bundle-adjustment.md`, `reconstruction-growth.md` and `descriptor-matching.md` now describe refusals, not panics. Branch `hyg-fix2-1113-06-sweep-solver-panics`. Still open: the `# Panics` survey in the first status line, and the spec sentences that describe those functions' panics as the design (for example `baseline-direction.md`, `reprojection-residuals.md`, `zncc-self-similarity-radius.md` and `sfmtool-pinhole-kernels.md`)._

> _Status (2026-12-09): **Partially done** — four of the specs that line names. `reprojection_residuals` returns `ReprojectionInputError` and `baseline_directions` returns `BaselineInputError` for arrays whose lengths do not fit together, offsets that decrease or run past the rows, and observation indexes past the images or points; `zncc_self_similarity_radius` and `zncc_self_similarity_parts` return `SelfSimilarityInputError` for a malformed tile, data flags of the wrong number, a template outside the tile and a parts bitmap that is not square or is under 3 x 3, and an empty template now has no reading. Their bindings drop the checks the core now makes and raise `ValueError` with its message; `read_tile_ellipse` and `member_zncc_self_similarity_parts` return `None` for input the reading refuses, and cluster refinement's capped-cell gate reads a member grid under 3 x 3 (`resolution` 2) as nine cells with no reading, so it refuses the member, where it used to panic. `baseline-direction.md`, `reprojection-residuals.md` and `zncc-self-similarity-radius.md` describe the refusals, and the kernel bounds `zncc-self-similarity-radius.md` says are asserted are stated as an internal invariant. `sfmtool-pinhole-kernels.md` no longer says the bundle adjustment panics on an image adjustment, which it has refused with `BaInputError::ImageAdjustment` since `hyg-fix2-1113-06-sweep-solver-panics`. Branch `fix-1207b-39-panics-survey`. **Needs decision** for the rest of `sfmtool-pinhole-kernels.md`: `CameraIntrinsics::with_adjustment` panics on an adjustment `check_adjustment` refuses, and so, through it, do `ImageSet::image_intrinsics` (about 47 library callers), `all_image_intrinsics`, `image_intrinsics_list` and `ImageIntrinsicsList::new` on an `ImageSet` whose public fields hold one; and the projection methods panic on non-zero rolling-shutter rates set on another model through the public `CameraIntrinsics::rolling_shutter` field. The choice is between returning a `Result` from `with_adjustment`, `image_intrinsics` and the list builders, and validating an `ImageSet` when it is built, with private fields, so those can state why they cannot fail; and, for the rates, between a private `rolling_shutter` behind a checked setter and treating rates on another model as no valid projection, since a `Result` on every projection method reaches every per-pixel caller. Still open: the rest of the `# Panics` survey in the first status line, and `read_tile_ellipse`, a public function that returns `None` both for planes that do not form a tile and for a reading with no finite axes, where the standard asks for an error; `TilePlanes` has public fields, so validating it where it is built would let `read_tile_ellipse` and `BitmapScorer` state why the reading cannot refuse._
>
> _Status (2026-12-10): **Partially done** — the `patch/` kernels of the survey's index list and `member_coherence`'s length sites. A shared `PatchInputError` (`ViewOutOfRange`, `Length`, `MatrixSize`, `PositionOutOfRange`, each naming the argument) and `PatchKernelError` (`Input` or `Photograph`) in `sfmtool_core::patch` carry the refusals, made before anything is read. `localize_patch_keypoints` and `localize_patch_cloud_keypoints` return `LocalizeError::Input` for an image past `views` and for seeds, references or per-patch lists that are not parallel; the batch, which returned `PhotographReadError`, now returns `LocalizeError` and so reports `OutOfMemory` for a search no machine can allocate, where it panicked, and `spawn_candidate_tracks` passes that on as the new `SpawnError::OutOfMemory`. `TrackReferences::build`, `refine_patch_keypoints`, `refine_view_against_reference`, `refine_patch_cloud_keypoints`, `member_zncc_matrix`, `validate_member_coherence`, `validate_patch_cloud_member_coherence` and `read_track` (whose members reach the matrix) return `PatchKernelError::Input` for the same input; `MemberMatrix::from_zncc`, `from_zncc_scales` and `from_zncc_blur_matched` return `PatchInputError` for a table that is not `k × k` or coarse factors not parallel to the coarse tables; `TrackBlurs::pair` and `assessment` return `PositionOutOfRange` for a position past the track's views. Their `# Panics` sections are gone; the bench, add-image-to-tracks, spawning and the stored bitmap's render, which build valid input, state why at their `expect`, and the bindings keep their own checks, whose messages name the point, and map the errors with `kernel_err`; `PatchCloud.localize_keypoints` still raises `InterruptedError` for a cancelled run, now from `LocalizeError::Cancelled`. Precondition decisions: `keypoint_localize:527`'s core outside the tile is an internal invariant (the function is private, and both its callers render the tile `R + 2 · margin` wide and read the core at `(margin, margin)`), so its assert stays with that reason; `:709`'s search buffer is caller input (`search`), so it is refused as above. Already fixed before this change: `observation_reading` and `render_patch_cloud_bitmaps` (`CloudRenderError`, through `check_cloud_render`) and `spawn` (`SpawnError`). Still open: in the index list, `stored_bitmap`'s `render_reference` and `render_patch_bitmap` (with their `keypoints` length check), `view_selection`'s `select_patch_views` (whose view-index panic is undocumented) and `select_patch_cloud_views`, and the geometry, reconstruction, `sfmtool-sfmr-format` and accessor items; `read_track`'s length and tile asserts; the rest of the parallel-slice list (`analysis/`, the constructors, `blur_matched/*`, `self_similarity`, `reference_view`, the `stored_bitmap` length sites, `track_views`, `cluster_refine`, `readings`, `edit`, `tile_rig`, `photograph_cache`); the invalid camera values; the `warp_map`, `row_map` and `adjusted_fixture` preconditions; and the decisions the 2026-12-09 line names. Branch `fix-1208-26-patch-kernel-panics`._
>
> _Status (2026-12-15): **Partially done** — `stored_bitmap`'s index and length sites. `render_reference` and `render_patch_bitmap` return `PatchKernelError::Input` for an image of `patch_views` past `views` and for `keypoints` not parallel to `patch_views`, before reading anything (`render_patch_bitmap` before its count of views decides there is no bitmap); `bitmap_planes` returns the new `PatchInputError::BitmapSize` for `rgba` that is not `R·R·4`; `BitmapScorer::score` and `score_tile`, `read_view_tile` and `score_against_bitmap` return the new `PatchInputError::TileSide` for a tile not the bitmap's side, and `score_against_bitmap` returns `Length` for `ellipses` not parallel to `observations`. Their `# Panics` sections are gone; the localizer's reference pick, the bench fit and evaluation, the whole-cloud render and readings, and add-image-to-tracks build valid input and state why at their `expect`; `sfmtool.patches.score_against_bitmap` keeps its own shape checks and raises `ValueError` with the core's message for the rest; `reference-view.md` and `blur-matched-zncc.md` give the new signatures. Still open: the rest of the list the 2026-12-10 line names, and `windowed_zncc`'s asserts and `TilePlanes`'s public fields under `blur_matched/*`, which a `TilePlanes` whose `values` or `data` do not cover its side still reaches through the scorer. Branch `fix-1214b-25-stored-bitmap-panics`._
>
> _Status (2026-12-15): **Partially done** — `view_selection`'s `select_patch_views` and `select_patch_cloud_views` return `PatchKernelError` and refuse, before reading anything, with `PatchKernelError::Input`: an image of `track_views` past `views` (which panicked on an out-of-bounds index), `track_keypoints` not parallel to `track_views`, and, in the batch, `track_views` or `track_keypoints` not parallel to the cloud, naming a patch's lists `track_views[i]` and `track_keypoints[i]`. Their `# Panics` sections are gone; `search_geometry`, which checks its reference views against `views` and gives each a pixel, states why at its `expect_photograph`, and `PatchCloud.select_views` maps the error with `kernel_err` as before. `patch-view-selection.md` describes the refusals. Still open: the rest of the list the 2026-12-10 line names. Branch `fix-1214b-26-view-selection-panics`._
>
> _Status (2026-12-15): **Partially done** — `read_track`'s length and tile asserts. `read_track` returns `PatchKernelError::Input` before reading anything for `keypoints`, `tiles` or `semi_axes` not parallel to `members` (`Length`), a tile whose samples are not square or that does not hold one valid flag per sample (the new `PatchInputError::MalformedTile`), and tiles of different resolutions or channel counts (the new `PatchInputError::TileMismatch`); its `# Panics` section is gone, and `reference-view.md` lists the refusals. `cell_agreement` and `pair_zncc_grid`, which it calls, keep their asserts, and are among the `reference_view` items of the parallel-slice list still open, branch `fix-1214b-27-read-track-asserts`._
>
> _Status (2026-12-15): **Partially done** — `photograph_cache:190` (`levels` 0), already fixed by PR #1312, which removed the `levels` argument: `PhotographCache::new` takes a `PhotographCacheOptions` and builds each photograph's pyramid at the depth its size gives (`ImageU8Pyramid::full_levels`), so no caller passes a level count and `new` has no assert or `# Panics`. A `tile_size` of 0 in the options does not panic either, since `PyramidLayout` takes a tile side of 0 as 1. Still open: the rest of the list the 2026-12-10 line names. Branch `fix-1214b-28-photograph-cache-zero-levels`._
>
> _Status (2026-12-16): **Partially done** — the survey items in the first status line that later PRs closed with no line here, each checked in its function, not only its doc: `point_or_bearing:112` (`track_rays` and `fit_usable_point` return `PointBearingInputError`, PR #1599); `adjacency_surfel_normals:184`, `observation_adjacency`, `observation_coverage` and `point_correspondence/by_coordinate` (each returns its own error enum, PR #1254); `ImageU8::new`, `ImageU8::get` (`get_pixel`, which returns `None` past the image) and `warp_map:169` (`WarpMap::new` returns `WarpMapError::DataLength`), PR #1491; and the `WarpMap` accessors with the `warp_map` (493, 646) preconditions, which return `None` past the map or before `compute_svd` / `compute_jacobians`, PR #1506. `geometry/reprojection:35` is the 2026-12-09 line's, PR #1565. This branch closes three more: `display_thumbnail_row` (`reconstruction/thumbnail:297`) returns the new `DisplayThumbnailError::ImageOutOfRange` for an index past the image set, before reading anything, and `DisplayThumbnailError::Cancelled` where it returned `Cancelled`; `PointSet::write_observation_readings` (`point_set:476`), which no code called, is deleted; and `feature_match/gather:29` is `pub(super)` `gather_rows`, whose callers pass reordered rows of arrays the public sweeps have already checked, so its doc now states that as the module's invariant rather than a `# Panics` on caller input. Still open: the rest of the survey, among them `image_set` (183, 268) and the `thumbnail` constructors (42, 93). Branch `fix-1216-12-panics-status-and-geometry`._

**Share the copied blocks the duplicate scan found outside the units read** (carried, last read never)
- Location (checks 3 and 4): as listed.
- Problem and proposed fix, one per pair, re-measured 2026-12-21:
  - `crates/sfmtool-core/src/bench/refine_normals.rs` copies `bench/refit_points.rs` (the run errors, the report type and the parallel driver): now 34 shared core lines (was 27), 42 in their tests (was 36), 20 in the viewer's `state/edits/{refine_all_normals,refit_all_points}/tests.rs` (was 27); 80 identical lines of 30 or more characters by check 4, and a third copy of the run error at `bench/fill_surface_gaps.rs:544` (54 lines shared with `refine_normals.rs`). Fix: one bench run-error enum and a generic run report and driver (with "Fold the bench error enums").
  - `geometry/epipolar_estimation.rs` `draw7` and `geometry/homography_estimation.rs` `draw4` are the same sampler, and the LO refit and adaptive termination are copied (16 lines, was 23). Fix: a const-generic `draw_distinct::<K>` beside `numeric::splitmix64` and one LO/termination helper.
  - `src/sfmtool/_commands/match.py` and `solve.py` hold the same selection-to-paths-to-workspace block (34 lines at 30 characters, was 20). Fix: a `_commands/_image_selection.py` helper.
  - `crates/sfm-explorer/src/camera_model_proposal/job.rs` and `track_table_panel/job.rs` hold the same quiet-task job driver (30 lines, was 25). Fix: a generic one in `background`.
  - Test fixtures (low priority): `patch/keypoint_{localize,subpixel}/tests.rs` (53, was 56); `tests/test_per_image_{intrinsics,lens_corrections}.py` (44, was 49); sfmr-format `tests/{lens_corrections,per_image_adjustments}.rs` (27, was 40; `fn temp_dir` copies 5 → 0); `mcp/tests/{input,widgets}.rs` (29, was 33); `tests/patch/test_patch_keypoint_{localization,subpixel}.py` (29, was 30); `tests/xform/test_{localize,refine}_keypoints.py` (21, was 23); matches and sfmr `tests.rs` (59, was 54). The core `bundle_adjust` `corrections.rs` pair is outside this run's scope.
- Effort: low each.
- Risk: low.

**Use one name per CLI setting across sibling commands** (carried, last read never)
- Location (check 6): `src/sfmtool/_commands/`.
- Problem: re-measured 2026-12-21, all five remain: `camrig spherical-tiles --n` against `panorama --n-tiles`; `densify --filter-max-reproj-error` against `xform --filter-by-reprojection-error`; `explorer-call --out-dir` against `align --output-dir`; `solve --seq-overlap` (`WINDOW,OVERLAP`) against `match --sequential-overlap` (a pair count); `embed-patches --max-obliquity-deg` against the glossary's "viewing angle". 0 implementation suffixes among 444 flag uses (228 distinct flags).
- Proposed fix: `--n-tiles`; one reprojection-error filter spelling; `--output-dir`; distinct names for the two overlap settings; `--max-viewing-angle-deg`; record the choices in `specs/GLOSSARY.md`.
- Effort: low.
- Risk: medium — CLI flags are public.

**Rule on error-message capitalization** (carried, last read never)
- Location (check 5): `crates/sfmtool-archive-io/src/lib.rs` and `crates/*-format/src/types.rs` error-enum prefixes; `sfmtool-colmap`.
- Problem: re-measured 2026-12-21 (capitalized / lowercase error strings, tests excluded): core 1 / 263, py 0 / 103; archive-io 5 / 6, camrig 5 / 1, colmap 11 / 0, kdf 3 / 7, matches 5 / 1, sfmr 5 / 5, sfmr-patch 3 / 3 (a new crate that split down the middle), sift 6 / 2. The viewer's 31 capitalized strings are user-facing refusal sentences, not error types. The glossary has not ruled.
- Proposed fix: lowercase, the Rust API guidelines' form and the house majority; record it in `specs/GLOSSARY.md` and change the format crates and COLMAP.
- Effort: low.
- Risk: low — tests that match message text change.

**Remove the documented exceptions the check found, once confirmed** (carried, last read never)
- Location (check 15): `specs/core/reconstruction/edited-reconstruction.md:908` (item 1), `specs/gui/mcp-server.md:8209` (item 3).
- Problem: re-measured 2026-12-21: item (1), the per-image hash vectors held in the point set, is still open. Item (3) is partly met: `WINDOW_KEYS` is tied to the schema by a test (`mcp/tests/catalog.rs:1828`), but `mcp-server.md:8209` still calls `set_window_layout` "the exception". The new exceptions this run's check 15 found are in the finding "Remove the documented exceptions check 15 found this run". [A convention has no documented exceptions](../specs/STANDARDS.md#a-convention-has-no-documented-exceptions).
- Proposed fix: item (1) as the maintainer decides; item (3): restate the rule as "derived from the schema, or tied to it by a test", which the code already meets, and delete the exception sentence.
- Effort: low.
- Risk: low.

> _Status (2026-11-14): **Partially done** — every candidate read. Not exceptions, reworded so they no longer read as one: `camera-model-registry.md`'s purpose now says the table has fixed-arity and `custom` entries (the `custom` block is part of the registry's design); `mcp-server.md`'s "code's word wins" default now says it covers what no rule above names, so `quaternion_wxyz` for the view's attitude is the earlier rule applying, not a departure; its window-block paragraph says `monitors` is not part of the `AppState::window` snapshot (a description of data, not a rule); its bench-family paragraph says reading tools and `select_bench_observations`, a selection, push no version; `background/mod.rs` and `background-tasks.md` state the node rules as applying to a source whose work waits for its node (`QuietSource::waits_for_its_node`), a per-source property, not an exception; `mcp/edit.rs` names `background_reply` as a third reply shape, since the worker-run edits are still one `AppState` call that pushes a version. The `entries.rs` and `patches/cloud.rs` items are handled by their own findings. Branch `hyg-fix2-1113-12-documented-exceptions`. **Needs decision** on three real exceptions, each a design change: (1) `edited-reconstruction.md` § "`ObservationSource` straddles the split": the per-image hash vectors live in the point set against the split-by-index rule; either move them into the image set (a refactor of `ObservationSource` across 57 files, with a second discriminator the spec argues against) or restate the split rule for all fields so it covers a per-image column selected by the point set's discriminator. (2) `archive-container.md` § "Every entry is a zstandard frame" and the entry-count paragraph, with `kdf-file-format.md` § "Where this format departs from the container conventions": `.kdf`'s `.frames` entries and grouped chunk entries; either change the `.kdf` format or restate the two container conventions with the conditions `.kdf` meets (entry count that grows with the data; fields always read together) as rules every format follows. (3) `mcp-server.md` § "Schema and parser cannot drift": `set_window_layout`'s document is read by the layout parser, which must build without the `mcp` feature and so keeps its own `WINDOW_KEYS` rather than deriving them from the catalog schema; either build the schema's `window` keys from the `crate::window` constants (and add one for `monitor`'s `position`/`size`, which no test ties to the schema today) or restate the rule as "derived from the schema, or tied to it by a test" and have the catalog walk probe the layout parser too._

> _Status (2026-11-22): **Partially done** — decided by the maintainer on 2026-11-21 for item (1): `keypoints_xy` becomes a column every version 17 file carries, and then moves out of `ObservationSource` into the point set, so the enum holds only how an observation is identified. The first step, `tracks/keypoints_xy` required in version 17 `sift_files` files, is on branch `sfmr-v17-require-keypoints`; moving the column out of the enum is still open. For item (2), decided by the maintainer on 2026-11-21: the container conventions are restated as rules `.kdf` meets (one entry per field in a format whose entries the schema fixes; arrays always read together may share an entry in a format whose entry count grows with its data, with the layout described in the format's metadata; `.zst` for one frame and `.frames` for concatenated frames with an offsets entry), and `.kdf` adds a `chunk_layout` legend to its metadata; not done yet. Item (3) still needs a decision._

> _Status (2026-11-22): **Partially done** — item (1)'s first step merged as #1349, and its second step is done: `keypoints_xy` moved out of both `ObservationSource` variants into `PointSet::keypoints_xy`, an ordinary per-observation column selected with the tracks by every edit, subset, mask, merge and materialisation, so the enum holds only how an observation is identified (`SiftFiles { feature_indexes, feature_tool_hashes, sift_content_hashes }`, `EmbeddedPatches { image_file_hashes }`). The column stays an `Option`: it is `Some` for every `embedded_patches` value (`validate_observation_columns` refuses one without it) and every value read from a version 17 file, and `None` only for a version 16 `sift_files` value whose `.sift` files cannot supply it, which opens today and which a save refuses; making it non-optional would stop such a file from opening and is left for a maintainer decision. `edited-reconstruction.md` no longer calls the enum an exception; it says the per-image hash vectors are addressed by image index and live in the point set, against the split rule. Still open in item (1): those per-image hash vectors. Item (2): the container rules merged as #1351, and `.kdf` version 4 is in PR #1353. Item (3) still needs a decision. Branch `observation-keypoints-column`._

### Carried from 2026-10-08

**Convert the remaining `mod.rs` files and rename the settings structs**
- Location:
  - 43 `mod.rs` files (m1, was 44), among them `features/mod.rs`, `features/cluster_match/mod.rs`, `features/kdforest/mod.rs` and `features/optical_flow/mod.rs` in the units read this run, `track_view/body/mod.rs`, `viewer_3d/mod.rs` and py `patches/mod.rs`. 338 modules use the `foo.rs`-beside-`foo/` form (was 245). Only `core/patch/mod.rs` was converted since 2026-11-13, and none was added.
  - 27 settings structs in `sfmtool-core` ending in `Params` or `Config` plus `CameraParams` (was 27), none added in any crate since 2026-11-13, including `CellPlaneParams`, `PiecewiseParams`, `GeometricFilterConfig` and `RelaxConfig`. They appear on 1,653 lines (1,375 by the same count at `929b62f0`). Core declares 95 `*Options` (was 58).
- Problem: [A Rust module with submodules is a file beside its directory](../specs/STANDARDS.md#a-rust-module-with-submodules-is-a-file-beside-its-directory) and [A settings struct is named *Options](../specs/STANDARDS.md#a-settings-struct-is-named-options). Convert each `mod.rs` while its module is being restructured anyway; do the struct renames as a batch, starting with `CellPlaneOptions` and `PiecewiseOptions`. `ConstellationParams` cannot become `ConstellationOptions`; see "Disambiguate the bench's flat re-exports".
- Proposed fix: rename the settings structs in two or three crate-scoped PRs, as clean breaks, updating the bindings and the Python `GeometricFilterConfig` class with them.
- Effort: medium. Risk: medium, because the types are public.

**Choose one word for the per-patch view lists in core and the bindings** (carried, last read never)
> _Status (2026-10-17): **Partially done** — decided by the maintainer on 2026-10-17: `track_views` for a track's images read from the reconstruction, `patch_views` for the ordered per-patch list a driver evaluates against, not "set" because the lists are ordered; one `patch::track_views_from_reconstruction` and one `patch::track_keypoints_from_reconstruction` (new `patch/track_views.rs`) replace `normal_refine::view_indices_from_reconstruction`, `member_coherence::member_views_from_reconstruction` / `member_keypoints_from_reconstruction` and the `view_selection` / `keypoint_localize` forwards; the batch drivers, one-patch kernels, bench locals and bindings take `patch_views` / `patch_keypoints` (was `view_sets`, `view_set`, `member_views`, `view_indices`, `starting_keypoints`, `member_keypoints`, `patch_view_keypoints`), `select_views(candidate_views=…)` becomes `track_views=…`, "view set `G`" becomes the patch's views `G` in the specs and doc comments, and the glossary has a "Per-patch view lists" section, branch `decided-1017-04-patch-views`. Still open: `patch::run_over_cloud`._

> _Status (2026-10-31): **Partially done** — `refine_patch_cloud_normals` was deleted with the photometric normal search, so four batch drivers repeat the skeleton rather than five, PR #1082. Still open: `patch::run_over_cloud`._
- Location: the four core batch drivers in `crates/sfmtool-core/src/patch/` (`keypoint_localize.rs`, `keypoint_subpixel.rs`, `member_coherence.rs`, `view_selection.rs`), beside `PatchCounter` in `patch.rs`.
- Problem: re-measured 2026-12-21: `run_over_cloud` has 0 hits; the drivers still repeat the length check, `PatchCounter::new`, the `par_iter` with a cancel check and `counter.finished()`.
- Proposed fix: add `patch::run_over_cloud` beside `PatchCounter` and have the four drivers call it, taking only `&Progress`.
- Effort: medium. Risk: medium, because both the Rust and Python names are public.

**Share the Levenberg–Marquardt damping step** (carried, last read 2026-10-08)
- Location: `geometry/pose_refine.rs`, `geometry/resect_images/finite.rs` (`refit` at `:373`), `reconstruction/triangulation/points.rs`, `analysis/cluster_census/group_consistency.rs`, `camera/refit_intrinsics.rs`, `reconstruction/triangulation/point_or_bearing.rs`; the bundle-adjustment copies are outside this run's scope.
- Problem: re-measured 2026-12-21: 13 `lambda *=` sites in 6 files outside the bundle adjustment; `numeric` has no `marquardt` helper (0 hits); `INVALID_RESIDUAL` is defined 4 times (3 outside the bundle adjustment); `finite::refit` is still a copy of `pose_refine`'s 6-DoF refit.
- Proposed fix: collapse `finite::refit` onto `pose_refine` first; then one `numeric::marquardt_step`; one crate-level `INVALID_RESIDUAL`.
- Effort: medium. Risk: medium, because convergence must stay bit-identical.

> _Status (2026-12-29): **Partially done** — `pose_refine`, `finite::refit`, `bundle_adjust/pose_refinement.rs` and the bundle solve take the damped diagonal from one module, `geometry/damping.rs`, branch `bundle-adjust-relative-damping`. Still open: `finite::refit` is a copy of `pose_refine`'s refit, and each solver has its own ladder._

**Give the bundle-adjustment kernel an options struct and split `solve_lm`'s setup** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`.
- Problem: not re-measured: bundle-adjustment code is outside this run's scope, since another agent owns it. The 2026-11-13 text: `pub fn bundle_adjust` takes 26 arguments, fifteen of them caller-chosen settings passed positionally, and `solve_lm` has about 465 lines of setup before its loop.
- Proposed fix: a `BaOptions` struct; a private `RoundLayout::new` from the setup; the constraints in `bundle_adjust/constraints.rs`.
- Effort: medium. Risk: medium; the numerical fixtures must hold.

> _Status (2026-12-09): **Not done** — the kernel's signature is unchanged and there is no `BaOptions`. The two `reconstruction_growth.rs` call sites named above are now one, in `reconstruction_growth/point_subset_adjustment.rs`: `bundle_adjust_point_subset` takes its settings as a `PointSubsetAdjustmentOptions` and passes them to the kernel positionally, four `false` in a row among them. The production callers are that one, `rotation_init.rs` and `reconstruction/bundle_adjust.rs`, branch `bundle-adjust-point-subset`._

**Share the cluster pair tables between the focal vote and rotation initialisation** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-core/src/geometry/focal_vote.rs:459-1008` and `geometry/rotation_only/pairs.rs:109-123`.
- Problem: re-measured 2026-12-21: `PairAccum`, `ImageClusters` and `build_pair_tables` are still defined in both; no `cluster_pairs.rs` exists.
- Proposed fix: a private `geometry/cluster_pairs.rs` both call.
- Effort: low–medium. Risk: low.

**Disambiguate the bench's flat re-exports** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-core/src/bench.rs` (18 `pub use` blocks, was 14), `features/kdforest/constellation.rs`, `bench/search.rs`.
- Problem: re-measured 2026-12-21, growing: 342 names are re-exported flat into `bench::` (was 263). The collisions named before are all present (`ConstellationOptions`, `ConstellationSeedOptions` and kdforest's `ConstellationParams`; `ClusterMember` and `ClusterMembers`; the descriptor search's generic `SearchOptions`, `SearchError`, `Found`, `DEFAULT_RADIUS_PX`). `ConstellationParams` has 56 references; `search.rs` is not renamed.
- Proposed fix: `ConstellationParams` → `ConstellationQueryOptions`; `search.rs` → `descriptor_search.rs` with `DescriptorSearch*` types; either suffix the cascade member options `*MemberOptions`, or stop re-exporting them flat.
- Effort: medium. Risk: low.

**Share the constellation sizing rule, and drop a dead override** (carried, last read 2026-10-08)
> _Status (2026-10-09): **Partially done** — dropped the dead override: `nearby/constellation.rs` and `track_at_pixel/members.rs` now pass `ConstellationParams::DEFAULT` and set the bar only on `SearchOptions::min_inliers`, and the `sfmtool-py` `search_descriptors` binding fills the unread field from the query defaults instead of its `min_inliers` argument (which still sets `SearchOptions::min_inliers`, so no public signature changed). The viewer at `sfm-explorer/src/bench.rs` already used `..SearchOptions::default()` and needed no change. Still open: the shared `DEFAULT_CONSTELLATION_FEATURES` constant and a `SearchOptions::sized_for` constructor. Branch `hygiene-fix-1009-10-constellation-min-inliers`._
- Location: the target of 50 features in `bench/nearby/constellation.rs`, `bench/track_at_pixel.rs` (`constellation_target`) and viewer `bench.rs` (`SEARCH_TARGET_FEATURES`); the sizing call built by hand in three places.
- Problem: re-measured 2026-12-21: `DEFAULT_CONSTELLATION_FEATURES` and `sized_for` have 0 hits; the target is written 3 times; 3 hand-built `SearchOptions`.
- Proposed fix: a `kdforest::DEFAULT_CONSTELLATION_FEATURES` constant and a `SearchOptions::sized_for(width, height, keypoint_count, target, min_inliers)` constructor.
- Effort: low. Risk: low.

**Move the shared bench inputs out of `track_at_pixel`, and reuse its helpers** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-core/src/bench/track_at_pixel/{neighbourhood,finish}.rs`; `track_at_pixel/members.rs:732` (`local_prior`); the options in `bench/track_at_pixel.rs`.
- Problem: re-measured 2026-12-21: no `bench/sources.rs`; 10 non-test `nearby/` files import from `track_at_pixel` (15 with the tests); `local_prior` still splits depths into modes inline; `SweepOptions` and `ConstellationOptions` each restate `prior_radius_px`, `prior_k` (10 against 8) and `depth_mode_gap`.
- Proposed fix: a bench-level `sources.rs`; `local_prior` calls the helpers; a nested `LocalPriorOptions` in each member's options, keeping the per-member values.
- Effort: low–medium. Risk: low to medium, because Python's dotted option keys would change.

**Share the viewer's pixel-job setup and the `TrackMeasurement` serialisation contract** (carried, last read 2026-10-08)
- Location: viewer `bench/nearby_tracks.rs` and `bench/track_at_pixel.rs`; `created_points` at viewer `bench.rs:3721` and `bench/nearby_tracks.rs:586`; the Python and MCP `TrackMeasurement` serialisers.
- Problem: re-measured 2026-12-21: the two jobs share 31 long lines (was 33); `created_points` is still written twice; no `pixel_query` module exists.
- Proposed fix: a viewer `bench::pixel_query` module; one `.sift` policy chosen on purpose; `CreatedPoints::of(value, indexes)`; a key-coverage test per serialiser.
- Effort: low–medium. Risk: low; the refusal text is pinned.

**Fold the bench error enums** (carried, last read never)
- Location: `crates/sfmtool-core/src/bench/fit.rs:306` (`From<EvaluateError> for FitError`); the seven `NoPatchFrame` variants; the run errors of `refine_normals.rs`, `refit_points.rs` and now `fill_surface_gaps.rs:544`.
- Problem: re-measured 2026-12-21: `FitError` still repeats `EvaluateError` variants through a field-by-field `From`; 7 `NoPatchFrame` variants; 3 run-error enums with the same variants (was 2). `evaluate.rs` and `fit.rs` share 79 identical lines of 30 or more characters by check 4.
- Proposed fix: `FitError::Evaluate(EvaluateError)`, one shared no-patch-frame precondition error, one shared run error for the three bench runs, and `bench::QueryError` for the query refusals.
- Effort: low–medium. Risk: low.

**Split the bench's largest files along their sections** (carried, last read 2026-10-08)
- Location and problem, re-measured 2026-12-21:
  - **Core `bench/tests.rs`: 8,791 lines, 195 tests** (was 8,368 and 190).
  - **`mcp/tests/bench.rs`: 5,724 lines** (was 5,348).
  - **Viewer `bench.rs`: 3,735 lines** (was 3,386): focus and recent-item state, synchronous steps, and background jobs.
  - **Core `steps.rs`: 3,645 lines** (was 3,577).
  - **`nearby/*_tests.rs`**: 4 files (was 3).
  - **`scripts/track_at_pixel/anchors.py`: 2,171 lines** (was 2,160), with the five `*_impl` switches.
- Proposed fix: continue `bench/tests/` per production module; split viewer `bench.rs` into `bench/focus.rs` and `bench/jobs.rs`; split `steps.rs` into `steps/{create,verdicts,gestures,thresholds,split}.rs`; move the nearby tests to the form "Decide one layout for a module's extra test files" settles on; decide whether to delete the Python references in `anchors.py` or keep them under a parity test.
- Effort: medium (mechanical moves). Risk: low.

**Move photograph decoding and the history cursor out of `state/edits.rs`** (carried, last read 2026-10-08)
- Location: `crates/sfm-explorer/src/state/edits.rs`, 2,746 lines (was 2,458).
- Problem: re-measured 2026-12-21: `DecodedViews` and `ViewSources` (from `:655`) decode photographs for any worker job, and the undo/redo/jump cursor (with `CursorMove` at `:2655`) is a separate concern.
- Proposed fix: `state/views.rs` and `state/history.rs`, following the `edits/switch_camera_model.rs` pattern.
- Effort: low. Risk: low.

**Split `track_view/body` and `viewer_3d` by concern, converting their `mod.rs`** (carried, last read 2026-10-08)
- Location: `track_view/body/mod.rs` (3,816 lines, was 2,860), `track_view/body/table.rs` (2,793 lines, was 2,617; `draw_row` 607 lines, was 519), `viewer_3d/mod.rs` (2,502 lines, was 1,807).
- Problem: re-measured 2026-12-21, growing fast: `body/mod.rs` grew by a third and `viewer_3d/mod.rs` by 38% since 2026-11-13. `body/mod.rs` carries the cell text and colour helpers and the header and summary drawing; `draw_row` draws every column inline; about a third of `viewer_3d/mod.rs` is camera transitions and camera-view mode.
- Proposed fix: split `body/` into `cells.rs` and `header.rs`, with one draw method per column group; split `viewer_3d/` into `transition.rs` and `camera_view.rs`; convert both `mod.rs` files in the same change.
- Effort: medium. Risk: low; the headless tests run whole frames.

**Share the bench handle reach between the two views** (carried, last read 2026-10-08)
- Location: `image_detail/bench_track.rs` and `viewer_3d/bench_track.rs`.
- Problem: re-measured 2026-12-21: `HANDLE_HIT_RADIUS` and `EDGE_HIT_WIDTH` are still defined twice each, with the `nearest` closure; the two files share 22 identical lines.
- Proposed fix: move them to `crate::bench`. The test order deliberately differs between the two views and stays.
- Effort: low. Risk: low.

**Settle the per-image array keyword names, and range-check `match_image_pairs_batch`** (carried, last read 2026-10-08)
> _Status (2026-10-09): **Partially done** — `match_image_pairs_batch` now checks list lengths, pair image indexes and camera indexes (negative or out of range) and raises `ValueError` instead of `PanicException`; it still takes `int64` camera indexes, branch `hygiene-fix-1009-03-pair-index-range-check`; the keyword spellings (`camera_indexes`/`camera_indices`/`image_camera`, `quaternions_wxyz`/`quats_wxyz`, `translations`/`translations_xyz`, `obs_*`/`track_*_indexes`) and the switch to `uint32` still need a maintainer decision._
- Location: `crates/sfmtool-py/src/matching/image.rs`, `patches/views.rs`, `fileio/camrig.rs`, `fileio/sfmr.rs`, `reconstruction/sfmr_reconstruction.rs`, `geometry/convention.rs`, and the new `reconstruction/triangulate_points.rs:147-148,414`.
- Problem: re-measured 2026-12-21 (binding parameter lines, bundle-adjust files left out): `camera_indexes` 7, `camera_indices` 1, `image_camera` 1; `quaternions_wxyz` 17, `quats_wxyz` 5; `translations` 16, `translations_xyz` 6; `obs_image` 3 and `obs_point` 2 against `track_image_indexes` 6 and `track_point_indexes` 5. The new triangulate-points binding adds `obs_*` and `quats_wxyz`.
- Proposed fix: a glossary entry naming `camera_indexes`, `quaternions_wxyz` and `translations_xyz`, which match the file formats; `match_image_pairs_batch` takes uint32; a registration test that refuses the retired spellings.
- Effort: medium. Risk: medium, because keyword callers change.

**Make the format binding signatures match, and decide the sweep bindings' future** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-py/src/fileio/kdf.rs:205` (`write_kdf`), `crates/sfmtool-py/src/matching/sweep.rs` (509 lines).
- Problem: re-measured 2026-12-21: `write_kdf(forest, path, …, compression_level)` still puts the data first and calls its level `compression_level`, while every sibling takes `(path, data, zstd_level)`; check 14's I/O table shows it as the one row that differs. The six sweep bindings still have no callers outside their tests.
- Proposed fix: `write_kdf(path, forest, …, zstd_level)`; either drop the sweep bindings, or rename them to the `match_image_pair` spellings with one shared pair-geometry parser.
- Effort: low. Risk: low–medium.

> _Status (2026-12-08): **Partially done** — `verify_kdf`, now in `sfmtool.fileio`, returns `(is_valid, errors)` like the other verifiers, and `specs/python-bindings.md` § "Format errors" states that contract, branch `fix-1207b-14-kdf-fileio-shape`. Remaining: `write_kdf` still takes `(forest, path)` and `compression_level`, and the sweep bindings._

**Split `kdf-format/src/read.rs` by job** (carried, last read 2026-10-08)
- Location: `crates/sfmtool-kdf-format/src/read.rs`, 1,823 lines (was 1,663).
- Problem: re-measured 2026-12-21 by this run's test-coverage gap read: one file still holds five jobs: raw ZIP I/O (28–195, 1321–1348, 1717–1820), the `KdfFile` API (289–963, 1110–1319), content verification (965–1108), metadata validation (1350–1622) and node decoding (1624–1715). `read/` holds only `profiling.rs`.
- Proposed fix: `read/integrity.rs`, `read/metadata.rs` and `read/raw.rs` beside `read/profiling.rs`.
- Effort: medium. Risk: low.

**Rule on `indexes` / `indices` and on count names** (carried, last read 2026-10-08)
- Location: core `track_image_indices`, `subset_by_image_indices(image_indices)`; Python `SfmrReconstruction.subset_by_image_indices`, `src_indices_for_tile`, `num_*` / `n_*` names.
- Problem: re-measured 2026-12-21: `indexes` is the majority: core 1,644 lines in 187 files against 362 in 91 (was 940 / 122 against 319 / 76); binding source 718 against 96; the same three binding keywords on `indices` (`match_image_pairs_batch(camera_indices)`, `subset_by_image_indices(image_indices)`, `delete_points(indices)`). Binding method names: 15 `*_count`, 3 `num_*`, 2 `n_*`. The KDF tree classes still have `.len()` at 4 sites and no `__len__`. The glossary has no entry.
- Proposed fix: glossary entries for `indexes` and `*_count`; rename the minority names; add `__len__`.
- Effort: low to decide, medium to rename. Risk: medium, because the names are public.

**Rename `SplitSettings` to `PieceSettings`** (carried, last read 2026-10-08)
- Location: `crates/sfm-explorer/src/bench.rs` (14 references).
- Problem: re-measured 2026-12-21: 14 references, 0 `PieceSettings`. The core calls the unit a piece (glossary "piecewise refinement").
- Proposed fix: rename the struct and its references.
- Effort: low. Risk: low.

> _Status (2026-12-22): **Superseded** — `SplitSettings` went with the Finite Difference Normal it held the settings of, branch `remove-grid-and-fd-normals`._

**Stop importing underscore names across subpackages, and enforce both naming rules with a test** (carried, last read 2026-10-08)
> _Status (2026-10-08): **Superseded** — the rule this finding assumed changed after the snapshot. AGENTS.md § "Python names and privacy" (PR #861) now gives `_` the standard meaning, internal to `sfmtool`, and lets code inside `src/sfmtool/` import an internal name from any subpackage, so the 42 cross-package imports are allowed. PR #868 enforces the part of the rule about the extension: `tests/test_module_layout.py` fails on a path into `sfmtool._sfmtool` from `tests/`, `scripts/` or `docs/`. Still open under the new rule: scripts that import internal Python modules (`sfmtool._workspace_image.read_workspace_image` at `scripts/add_image_to_tracks/harness.py:367`, `misses.py:47` and `scripts/track_at_pixel/context.py:160`; `sfmtool._cluster_patches._run_cluster_patches` and `feature_match._run._write_clusters_matches` at `scripts/track_at_pixel/dataset.py:218,221`; `feature_match._flow_matching` at `scripts/benchmark_flow_matching.py:114`), extending the layout test to them, and choosing which plain-named modules in module-path subpackages are helpers that should take `_` (`colmap/db_builders.py`, `merge/correspondences.py`, `merge/pose_refinement.py`, `camrig/pattern.py`, `rig/frames.py`, `sift/draw.py`, `motion/constants.py`, `flow_stats.py`, `ratio_band.py`, `analyze/point_or_bearing.py`)._

> _Status (2026-10-10): **Partially done** — `scripts/add_image_to_tracks/harness.py`, `misses.py` and `scripts/track_at_pixel/context.py` no longer import `sfmtool._workspace_image`; they read photographs with the public `sfmtool.fileio.read_image_rgb`. Still open: `scripts/track_at_pixel/dataset.py:218,221` (`_cluster_patches._run_cluster_patches`, `feature_match._run._write_clusters_matches`), `scripts/benchmark_flow_matching.py:115` (`feature_match._flow_matching`), extending the layout test to scripts, and the module-name question above. Branch `python-images-via-rust`._

> _Status (2026-10-31): **Partially done** — the scripts part is done: `scripts/benchmark_flow_matching.py` imports `flow_match_sequential` from `sfmtool.feature_match`, which now re-exports it; `scripts/track_at_pixel/dataset.py` runs `sfm cluster-patches` on its clusters file instead of calling `_cluster_patches._run_cluster_patches`, and writes that file with the new public `sfmtool.fileio.write_clusters_matches` (`write_clusters_matches` in `sfmtool-matches-format`) instead of `feature_match._run._write_clusters_matches`, which `sfm match --cluster` now writes through as well; and `tests/test_module_layout.py` parses every script's imports and fails on an internal `sfmtool` module or name, with no exceptions. Still open: the module-name question above. PR #1088._

> _Status (2026-11-08): **Partially done** — unchanged; the module-name question above is still open. Of the examples below, `rig/config.py`'s `_load_rig_config` no longer exists, since `rig_config.json` is read only by `sfm camrig cp` and the other commands refuse it. Branch `remove-rig-config`._
- Location: the ten plain-named modules in module-path subpackages, all still present on 2026-12-21: `src/sfmtool/colmap/db_builders.py`, `merge/correspondences.py`, `merge/pose_refinement.py`, `camrig/pattern.py`, `rig/frames.py`, `sift/draw.py`, `motion/constants.py`, `motion/flow_stats.py`, `motion/ratio_band.py`, `analyze/point_or_bearing.py`.
- Problem: only the module-name question remains; check 5 finds 0 plain-named modules in the re-exporting subpackages and 33 command modules for 33 `COMMANDS` rows.
- Proposed fix: choose, module by module, which of the ten are helpers that take `_` and which are public module paths, and record the choice in `specs/STANDARDS.md` § "Python names mark what is public".
- Effort: low. Risk: low, unless a module chosen as public is renamed.

**Share the flow display's advection hits, and choose one separate-file naming** (carried, last read 2026-10-08)
- Location: `src/sfmtool/visualization/_flow_display.py`, 732 lines.
- Problem: re-measured 2026-12-21: unchanged; no `_FlowHits`; the in-bounds mask, nearest-feature lookup and index remap appear three times, the distance loop twice; `sfm flow --separate` writes `<stem>_A`/`<stem>_B` while `sfm epipolar --separate` writes `<path>`/`<stem>_other`.
- Proposed fix: compute one `_FlowHits` in the driver, following the epipolar split (#793), and choose one naming for both commands.
- Effort: low, plus the naming decision. Risk: low; the file naming is user-visible.

**Extract the per-image step from `undistort_reconstruction_images`** (carried, last read 2026-10-08)
- Location: `src/sfmtool/_undistort_images.py`, 728 lines (was 691); the function is 487 lines (was 456).
- Problem: one function still warps and writes each image, makes the thumbnail, transforms and writes the SIFT features, remaps tracks, builds the cameras and rig frames and assembles the `.sfmr`; its loop is marked "Step 1" to "Step 6".
- Proposed fix: a `_undistort_one_image` helper and an `.sfmr` assembly helper, guarded by byte-identical output on `seoul_bull`.
- Effort: medium. Risk: low–medium.

**Parametrize the spline-camera binding tests** (carried, last read 2026-10-08)
- Location: `tests/rust_bindings/geometry/test_sfmtool_pinhole_rust_bindings.py` and `test_sfmtool_fisheye_rust_bindings.py`.
- Problem: they share 62 long lines (was 67); the parallel tests and helpers differ only in the model name and the `rho_max`/`theta_max` key.
- Proposed fix: one module parametrized over a model description; keep the seam tests in each file.
- Effort: low–medium. Risk: low.

## Folded from findings files

The `## Hygiene` sections of these five findings files are folded in here, each still-open finding with its status lines, and the files are deleted, since none holds another section: `2026-12-13-findings-colour-model-sfmr-format.md`, `2026-12-14-findings-fix-1214-12-ui-basic-windows-timeouts.md`, `2026-12-15-findings-fix-1214b-31-ui-basic-first-launch.md`, `2026-12-16-findings-fix-1216-26-bench-glossary-residue.md` and `2026-12-19-findings-fix-1219-03-browser-drag-button.md`. Their units were not read this run; each finding was re-measured by grep.

**`ImageSet`'s image and camera lists are public fields, so a caller can change them without the state that is parallel to them** (carried, last read never)
- Location: `crates/sfmtool-core/src/reconstruction/data/image_set.rs` (`ImageSet::images` at `:124`, `ImageSet::cameras` at `:112`, and the columns parallel to them: `per_image_adjustments`, `depth_statistics.images`, `depth_histogram_counts`, `thumbnails_y_x_rgb`, `measurements`, `rig_frame_data` and the colour model). Re-measured 2026-12-21: both fields are still `pub`; 102 lines under `crates/` assign to, resize or index-assign `image_set.images` or `image_set.cameras` (was 66 by the finding's count), 12 of them outside tests, test fixtures and the demo builders.
- Problem: nothing makes an edit of the lists keep the parallel state in step. Each column is handled where it is written: `to_sfmr_data` sizes the depth histograms from the image count, a save recomputes the depth statistics, `clone_with_changes` resets the histograms when the image count changed and validates the measurements at the end. `ImageSet::colour_model_in_step` lets an identity model of other counts stand for the identity model of the lists as they are, and a save refuses a fitted model of other counts, so an edit that changes the lists and forgets the model turns into a refused save, found only when the value is written, and a column that has no such check is silently wrong.
- Proposed fix: make `images` and `cameras` private to `sfmtool-core`, with read accessors and the few edits that exist as methods that carry every parallel column (append images, select and reorder images, replace a camera in place, replace the camera list with a map from old to new). The test fixtures that build a small image set get a constructor that takes the cameras and images and makes the parallel columns for them.
- Effort: high (about 100 edit sites and every read of the two fields outside the crate).
- Risk: medium — the change is mechanical, but it touches the binding's `clone_with_changes`, whose keyword arguments resize the lists one at a time.

**The cause of the slow frames on CI's Windows runners is not settled** (carried, last read never)
- Location: the `UIPROBE SLOW` line of `McpViewer::call` in `crates/sfm-explorer/tests/ui_basic.rs` (`:972-986`); the viewer's event loop and `APPLY_TIMEOUT` in `crates/sfm-explorer/src/mcp/server.rs`.
- Problem: in the four `ui-test-windows` failures of 2026-12-10 to 2026-12-14 (jobs 148840892972, 151178450410, 151527953636, 151785315840), two calls straight after the demo scene loaded met the viewer's apply timeout, then ten seconds, and once the process took more than ten seconds to exit after File > Quit. All four ran on AMD EPYC 9V74 hosts: of the 41 passing jobs whose logs were read, 7 ran on that CPU and 34 on others, so 4 of 11 jobs on it failed and none on any other. The apply timeout is now 30 s and the Quit wait 60 s, so such a frame no longer fails a test, but the logs gave only each test's total call time, so they did not show which frame was slow or why: a frame slow on a host that is slow at times, and a wake that a frame missed until a later event, both fit them, though calls of 5 to 9 s in passing runs, which a missed wake would not produce, favour the first. Not confirmed by running on such a host. Not re-measured this run: the `UIPROBE SLOW` line is in place.
- Proposed fix: read the `UIPROBE SLOW` lines, which name the test, the tool and the `call_ms` of each call of 5 s or more, over the next few weeks of CI. Slow calls whose `call_ms` spreads out and is answered say frames are slow; a call that fails at the apply timeout with nothing to draw, in a test that otherwise runs fast, says a wake was missed, which would be a viewer bug to fix in its event loop.
- Effort: low, to read the logs.
- Risk: low.

**What held up the start of the first viewer of one Windows CI job is not known** (carried, last read never)
- Location: the start of `sfm_explorer::run_with_args` and `App::open_window` in `crates/sfm-explorer/src/lib.rs`, before the GPU instance is created.
- Problem: in `ui-test-windows` job 152668431132 (run 49579938029, an AMD EPYC 9V45 host), the job's first viewer printed its MCP endpoint about 9.5 s after its spawn and began creating its wgpu instance 36.5 s after it, and had drawn no frame 69.6 s after it. On the same host the next viewer reached its wgpu instance about 1.6 s after its spawn and drew its first frame 21 s after it, and in the other 74 Windows jobs of 2026-12-13 to 2026-12-16 the first launch took 15.2 s or less. Between the endpoint and the GPU instance the GUI thread builds the event loop, the DirectManipulation manager and the fonts and creates the hidden window; the log does not say which of these took 27 s, or whether the host was stalled as a whole. Not re-measured this run: the `at=launch` probe line is in place.
- Proposed fix: read the `UIPROBE SLOW ... at=launch` lines the launch prints, with the job's `UIENV` lines, over the next weeks of CI. If a slow start recurs on hosts that run the rest of the suite at normal speed, log the time of each startup step at `info` level so a log shows which one is slow.
- Effort: low, to read the logs.
- Risk: low.

**Clear "world units" and the other retired glossary words outside the bench and patch code** (carried, last read never)
- Location: as of the status line below, only lines in bundle-adjustment files remain: `crates/sfmtool-core/src/geometry/bundle_adjust/tests.rs:2214,5960`, `crates/sfmtool-core/src/reconstruction/bundle_adjust/tests.rs:76`, `crates/sfmtool-py/src/geometry/bundle_adjust.rs:584` and `specs/core/geometry/bundle-adjustment.md:376,389,397`. Not re-measured this run, since those files are outside its scope.
- Problem: `specs/GLOSSARY.md` names these *scene units* (row "world-space unit / scene units"), a row's *score* (row "reference view"), and the *SIFT index* (row "SIFT index / descriptor index"). Where a line means the `world_space_unit` field rather than a length's unit, the word is *world-space unit*.
- Proposed fix: replace each with the glossary word, as the bench and patch code now does, once the bundle-adjustment work in progress lands.
- Effort: low.
- Risk: low — every line is a comment, a docstring or spec prose.

> _Status (2026-12-19): **Partially done** — "world unit(s)" / "world-unit" now read *scene units* in the comments, docstrings and specs listed, and "the world unit" where it means the field (`specs/gui/saving.md`, `specs/drafts/file-browser.md`) reads *world-space unit*, "bitmap scores" reads the two scores, plain and blur-matched, in `fileio/sfmr.rs` and the plain and blur-matched scores in `add-image-to-tracks.md`, and "descriptor index" reads *SIFT index*, the draft heading included; the same words where a line break splits them are replaced the same way in 13 more files, bench files among them; branch `fix-1219-13-glossary-residue`. Left for the bundle-adjustment work in progress: `crates/sfmtool-core/src/geometry/bundle_adjust/tests.rs:2214,5960`, `crates/sfmtool-core/src/reconstruction/bundle_adjust/tests.rs:76`, `crates/sfmtool-py/src/geometry/bundle_adjust.rs:584` and `specs/core/geometry/bundle-adjustment.md:376,389,397`. Kept as they are: the MCP catalog test and Track View test that assert the retired words are absent, the Version History lines in `format-versions.md` and `sfmr-file-format.md`, and two lines where "scores" is a verb (`crates/sfmtool-py/src/bench.rs:1907`, `specs/core/bench/editable-track.md:1604`). Private identifiers that still carry the words are recorded in `reports/2026-12-19-findings-fix-1219-13-glossary-residue.md`._
>
> _Status (2026-12-21): **Partially done** — the private identifiers that carried "world unit" and "bitmap scores" are renamed, and the findings file that recorded them is deleted, branch `fix-1220-15-private-glossary-renames`. The lines in bundle-adjustment files are still open._

**`other_mouse_button_down` and the eraser brush say Windows reports every button as Primary** (carried, last read never)
- Location: the doc comment of `other_mouse_button_down` in `crates/sfm-explorer/src/platform/mod.rs` (`:258`), and the comment above the eraser brush's `plain` test in `crates/sfm-explorer/src/viewer_3d/brush.rs`.
- Problem: both say that on Windows every mouse button reaches egui as the primary one, so egui alone cannot tell which button a press was. `platform::windows::restore_mouse_button` rewrites a right or middle press and release back into egui's `Secondary` and `Middle`, so the comments describe the input path as it was before that rewrite. Whether the guard is still needed is not settled: it may still matter for a button pressed while another is held, which Windows sends as `WM_POINTERUPDATE` rather than `WM_POINTERDOWN`, so `restore_mouse_button` does not rewrite it. Not confirmed by running. Re-measured 2026-12-21: the comment at `platform/mod.rs:258` is unchanged.
- Proposed fix: find out on a real window what egui sees for a chorded press, then either reword both comments to say what the guard still catches, or remove the guard from its four callers (Image Detail's and the 3D viewport's bench handles, the eraser brush, the measurement marks) if it catches nothing egui's own buttons do not.
- Effort: low.
- Risk: low — a wrong removal lets a right or middle drag grab a bench handle or paint with the eraser.

The other two findings of `2026-12-13-findings-colour-model-sfmr-format.md` were already resolved and are removed with the file, as AGENTS.md § "Quality reports" says: "`SfmrCamera::pinhole_params` panics on a camera without the keys it reads, and nothing calls it" (Done 2026-12-14, branch `fix-1214-10-pinhole-params-panic`) and "A save of a reconstruction whose camera count changed fails unless it stamps an operation" (Done 2026-12-14, branch `fix-1214-03-save-camera-count`).

## Closed since the last snapshot

No open finding of the 2026-11-13 report is closed by this run's numbers.

The 41 findings that already carried a Done or Superseded status in the 2026-11-13 report are not carried, among them its 2026-11-13 Top 3 (`apply_se3_to_camera_poses` and `filter_tracks_by_point_mask`, the hand-written medians and percentiles, and the `.matches` structural checks), "Treat points at infinity in four Python callers", "Run the refine-normals stored-bitmap test on a working grid the size of the patch". "Bridge a `ProgressCounter`…" is Superseded only in its mechanism and is carried. Their status lines stay in git history with the 2026-11-13 report.

## Design topics carried forward

These are proposals carried over from older snapshots, not hygiene findings. All three are still open.

- **A — Camera bookmarks:** `bookmark` appears nowhere in `crates/sfm-explorer/src` (0 files, measured 2026-12-21).
- **B — `sfm xform --crop`:** no file in `src/sfmtool/xform/` mentions `crop` (0 files, measured 2026-12-21).
- **C — Pose-aware per-tile source stacks:** `PerSphericalTileSourceStack` still builds only rotation-only stacks (`build_rotation_only`, `per_tile_source_stack.rs:288`); `WarpMap::build_with_pose_impl` exists (`camera/warp_map.rs:350`) (measured 2026-12-21).

## Explicitly not flagged

These are measurements, not verdicts: this repo has repeatedly grown a cleared file 30-90% within a month of clearing it. Each figure was taken on the date marked; the next snapshot re-runs them. Longest-function figures marked 2026-11-13 were not re-measured this run.

- `xform/_arg_parser.py`: 1,145 lines (878 on 2026-11-13, +30%) (measured 2026-12-21); longest function `parse_xform_args` 60 lines (measured 2026-11-13)
- `visualization/_epipolar_display.py`: 806 lines (was 818) (measured 2026-12-21); dispatcher `draw_epipolar_visualization` 189 lines (measured 2026-11-13)
- `_embed_patches.py`: 898 lines (was 869) (measured 2026-12-21); `embed_patches` 440 lines (measured 2026-11-13)
- `colmap/io.py` 1,061 lines, `compare/_core.py` 844, `_densify.py` 778, `analyze/summary.py` 954 (measured 2026-12-21); their longest functions 145, 314, 272 and 184 lines (measured 2026-11-13)
- `tests/conftest.py`: 2,010 lines (1,394 on 2026-11-13, +44%) (measured 2026-12-21)
- `sfmtool-py/src/reconstruction/edited.rs`: 1,501 lines (was 1,980) (measured 2026-12-21); `camera/refit_intrinsics.rs` 1,667 (unchanged) (measured 2026-12-21)
- `focal_vote.rs` 1,735 lines, `reconstruction_growth.rs` 1,511, `cluster_census.rs` 946 (measured 2026-12-21)
- `patch/keypoint_localize.rs`: 1,140 lines (was 973) (measured 2026-12-21)
- The `prof.rs` family: the matcher's own timing gate is in the finding "Move the cluster matcher's `SFMTOOL_CLUSTER_TIMING` onto `crate::profiling`"; `profiling.rs` 198 lines (measured 2026-12-21)
- `features/feature_match/polar.rs` 710 lines, py `matching/sweep.rs` 509 (measured 2026-12-21)
- GPU uniform structs marked "Must match WGSL" in core: 2 (measured 2026-12-21)
- The `numeric` median: `MEDIAN_ALLOWLIST` 29 entries, `QUANTILE_ALLOWLIST` 5, `ORDER_STATISTIC_ALLOWLIST` 9; check 18 kept 0 (measured 2026-12-21)
- `sfmtool-py/src/reconstruction/clone.rs`: 2,257 lines (1,891 on 2026-11-13) (measured 2026-12-21)
- `sfmtool-progress`: 33.3% comment lines; `lib.rs` 1,185 lines, 123 `//!` lines (was 110) (measured 2026-12-21)
- `_py`, `_rs`, `_impl`, `_inner` suffixes on Python-visible names: 0, check 6 (measured 2026-12-21)
- `build/tests.rs`'s `reference` module in the k-d forest: about 85 lines copied from the build on purpose, as the frozen test oracle its doc names (read in full 2026-12-21, `features/kdforest (rest)`)
- `features/kdforest` `KdForestF32`: no caller outside `kdforest/` but `LazyKdForestF32`, which the `.kdf` `float32` scalar type needs (read in full 2026-12-21)
- The covisibility build takes no `Progress`: a few hundred milliseconds at 10 million observations (`cluster-covisibility.md:103-106`) (read in full 2026-12-21, `features (rest)`)
- Test-coverage gaps judged not worth a test (Codecov `c91a6de7`): in `dock.rs`, the `rfd` file dialogs at `:1643-1663` and line 1322; in `viewer_3d/input.rs`, lines 58, 62, 132, 230-231, 438 and 444; in `kdf-format/src/read.rs`, the `unreachable!` arms, the budget subtractions and the operating-system I/O faults (2026-12-21)
- Test-coverage gaps judged miscounted (Codecov `c91a6de7`): `dock.rs:196,201-202,690,1437` and `kdf-format/src/read.rs:95`, which tests reach (2026-12-21)
- 3D viewer: Ctrl+Shift with a two-finger trackpad scroll zooms on Linux and pans on Windows, and `specs/gui/viewport-navigation.md` does not say which is meant; a question for that spec's next audit, not a hygiene finding (2026-12-21)

## Top 3

The fixes with the best effort-to-value ratio. Each item names a finding and links the section that holds it; its status is under the finding.

1. **Make `KdForest`'s build and batch searches return an error for bad input, as `LazyKdForest` does** (medium effort; a `PanicException` from Python today), in [§ `crates/sfmtool-core/src/features/kdforest (rest)`](#cratessfmtool-coresrcfeatureskdforest-rest-read-in-full).
2. **Extract the seoul_bull SIFT once for the CLI solve tests, and cap its features** (low effort; seven solve tests each extract the same SIFT), in [§ "Findings from the slow-test dives"](#findings-from-the-slow-test-dives).
3. **Refuse an empty or mismatched flow field instead of panicking in `advect_points` and `compose_flow`** (low effort), in [§ `crates/sfmtool-core/src/features/optical_flow (rest)`](#cratessfmtool-coresrcfeaturesoptical_flow-rest-read-in-full).

## Coverage

| Unit | Lines | Last deep read | Commit |
|---|---|---|---|
| `crates/sfm-explorer (rest)` | 4552 | never | - |
| `crates/sfm-explorer/src (rest 1)` | 4285 | never | - |
| `crates/sfm-explorer/src (rest 2)` | 4110 | never | - |
| `crates/sfm-explorer/src (rest 3)` | 4331 | never | - |
| `crates/sfm-explorer/src/action_log` | 4210 | never | - |
| `crates/sfm-explorer/src/add_images` | 1653 | never | - |
| `crates/sfm-explorer/src/app` | 4316 | never | - |
| `crates/sfm-explorer/src/background (rest)` | 4018 | never | - |
| `crates/sfm-explorer/src/background/tests` | 4124 | never | - |
| `crates/sfm-explorer/src/bench (rest)` | 4733 | never | - |
| `crates/sfm-explorer/src/bench/geometry` | 1715 | never | - |
| `crates/sfm-explorer/src/bench/live` | 1483 | never | - |
| `crates/sfm-explorer/src/bench/measurement` | 3179 | never | - |
| `crates/sfm-explorer/src/bench/nearby_tracks` | 1069 | never | - |
| `crates/sfm-explorer/src/bench/surface_tiling` | 1326 | never | - |
| `crates/sfm-explorer/src/bench/tests` | 2625 | never | - |
| `crates/sfm-explorer/src/bench/track_at_pixel` | 1119 | never | - |
| `crates/sfm-explorer/src/bundle_adjust_prompt` | 1422 | never | - |
| `crates/sfm-explorer/src/camera_lock` | 1830 | never | - |
| `crates/sfm-explorer/src/camera_model_proposal` | 4793 | never | - |
| `crates/sfm-explorer/src/cluster_patches` | 1671 | never | - |
| `crates/sfm-explorer/src/display_transform` | 1495 | never | - |
| `crates/sfm-explorer/src/dock` | 2932 | never | - |
| `crates/sfm-explorer/src/document` | 1037 | never | - |
| `crates/sfm-explorer/src/fonts` | 1835 | never | - |
| `crates/sfm-explorer/src/image_browser` | 2639 | never | - |
| `crates/sfm-explorer/src/image_detail (rest)` | 3679 | never | - |
| `crates/sfm-explorer/src/image_detail/intrinsics` | 4005 | never | - |
| `crates/sfm-explorer/src/image_detail/mod` | 1830 | never | - |
| `crates/sfm-explorer/src/image_detail/photograph_tiles` | 1766 | never | - |
| `crates/sfm-explorer/src/image_detail/tests` | 5870 | never | - |
| `crates/sfm-explorer/src/index_files` | 1161 | never | - |
| `crates/sfm-explorer/src/intrinsics_detail (rest)` | 4986 | never | - |
| `crates/sfm-explorer/src/intrinsics_detail/tests` | 3005 | never | - |
| `crates/sfm-explorer/src/layout` | 2869 | never | - |
| `crates/sfm-explorer/src/mcp (rest 1)` | 3534 | never | - |
| `crates/sfm-explorer/src/mcp (rest 2)` | 4468 | never | - |
| `crates/sfm-explorer/src/mcp/bench` | 2148 | never | - |
| `crates/sfm-explorer/src/mcp/edit` | 1437 | never | - |
| `crates/sfm-explorer/src/mcp/input` | 1134 | never | - |
| `crates/sfm-explorer/src/mcp/mod` | 3077 | never | - |
| `crates/sfm-explorer/src/mcp/tests (rest)` | 4291 | never | - |
| `crates/sfm-explorer/src/mcp/tests/bench` | 5724 | never | - |
| `crates/sfm-explorer/src/mcp/tests/catalog` | 1901 | never | - |
| `crates/sfm-explorer/src/mcp/tests/display` | 1167 | never | - |
| `crates/sfm-explorer/src/mcp/tests/edit` | 5224 | never | - |
| `crates/sfm-explorer/src/mcp/tests/input` | 1771 | never | - |
| `crates/sfm-explorer/src/mcp/tests/layout` | 1019 | never | - |
| `crates/sfm-explorer/src/mcp/tests/logged` | 1130 | never | - |
| `crates/sfm-explorer/src/mcp/tests/measurements` | 1160 | never | - |
| `crates/sfm-explorer/src/mcp/tests/render` | 2537 | never | - |
| `crates/sfm-explorer/src/mcp/tests/view` | 1162 | never | - |
| `crates/sfm-explorer/src/mcp/tests/widgets` | 1206 | never | - |
| `crates/sfm-explorer/src/mcp/tools (rest)` | 2864 | never | - |
| `crates/sfm-explorer/src/mcp/tools/catalog (rest)` | 3505 | never | - |
| `crates/sfm-explorer/src/mcp/tools/catalog/bench` | 1860 | never | - |
| `crates/sfm-explorer/src/mcp/tools/catalog/edit` | 1723 | never | - |
| `crates/sfm-explorer/src/mcp/widgets` | 1116 | never | - |
| `crates/sfm-explorer/src/measurement_marks` | 1503 | never | - |
| `crates/sfm-explorer/src/measurement_scale_prompt` | 1021 | never | - |
| `crates/sfm-explorer/src/measurement_view` | 4972 | never | - |
| `crates/sfm-explorer/src/measurements` | 2269 | never | - |
| `crates/sfm-explorer/src/patch_pictures` | 1167 | never | - |
| `crates/sfm-explorer/src/platform` | 1752 | never | - |
| `crates/sfm-explorer/src/progress` | 1059 | never | - |
| `crates/sfm-explorer/src/save_patch` | 1016 | never | - |
| `crates/sfm-explorer/src/scene` | 1076 | never | - |
| `crates/sfm-explorer/src/scene_graph (rest)` | 3488 | never | - |
| `crates/sfm-explorer/src/scene_graph/tests` | 5412 | never | - |
| `crates/sfm-explorer/src/scene_renderer (rest 1)` | 2626 | never | - |
| `crates/sfm-explorer/src/scene_renderer (rest 2)` | 3145 | never | - |
| `crates/sfm-explorer/src/scene_renderer/bench_track` | 1144 | never | - |
| `crates/sfm-explorer/src/scene_renderer/pipelines` | 3513 | never | - |
| `crates/sfm-explorer/src/scene_renderer/upload (rest)` | 4186 | never | - |
| `crates/sfm-explorer/src/scene_renderer/upload/tests (rest 1)` | 4623 | never | - |
| `crates/sfm-explorer/src/scene_renderer/upload/tests (rest 2)` | 516 | never | - |
| `crates/sfm-explorer/src/shaders` | 2655 | never | - |
| `crates/sfm-explorer/src/sift_index` | 1922 | never | - |
| `crates/sfm-explorer/src/state (rest)` | 4528 | never | - |
| `crates/sfm-explorer/src/state/edits (rest 1)` | 4040 | never | - |
| `crates/sfm-explorer/src/state/edits (rest 2)` | 3411 | never | - |
| `crates/sfm-explorer/src/state/edits/colour_model` | 1621 | never | - |
| `crates/sfm-explorer/src/state/edits/fill_surface_gaps` | 1029 | never | - |
| `crates/sfm-explorer/src/state/edits/retriangulate_fit` | 1030 | never | - |
| `crates/sfm-explorer/src/state/edits/tests` | 4178 | never | - |
| `crates/sfm-explorer/src/state/open` | 1556 | never | - |
| `crates/sfm-explorer/src/state/photograph_requests` | 3107 | never | - |
| `crates/sfm-explorer/src/state/save` | 1601 | never | - |
| `crates/sfm-explorer/src/track_table_panel (rest)` | 4773 | never | - |
| `crates/sfm-explorer/src/track_table_panel/tests (rest)` | 3631 | never | - |
| `crates/sfm-explorer/src/track_table_panel/tests/crop` | 1409 | never | - |
| `crates/sfm-explorer/src/track_view (rest)` | 1681 | never | - |
| `crates/sfm-explorer/src/track_view/body (rest)` | 2745 | never | - |
| `crates/sfm-explorer/src/track_view/body/mod` | 3816 | never | - |
| `crates/sfm-explorer/src/track_view/body/table` | 2793 | never | - |
| `crates/sfm-explorer/src/track_view/body/tests (own file)` | 7033 | never | - |
| `crates/sfm-explorer/src/track_view/body/tests (rest)` | 3990 | never | - |
| `crates/sfm-explorer/src/viewer_3d (rest)` | 4431 | never | - |
| `crates/sfm-explorer/src/viewer_3d/bench_track` | 1276 | never | - |
| `crates/sfm-explorer/src/viewer_3d/hud` | 1602 | never | - |
| `crates/sfm-explorer/src/viewer_3d/measurements` | 1513 | never | - |
| `crates/sfm-explorer/src/viewer_3d/mod` | 2502 | never | - |
| `crates/sfm-explorer/src/viewer_3d/tests` | 4085 | never | - |
| `crates/sfmtool-archive-io` | 3456 | never | - |
| `crates/sfmtool-camrig-format` | 2379 | never | - |
| `crates/sfmtool-colmap/src (rest)` | 2619 | never | - |
| `crates/sfmtool-colmap/src/colmap_db` | 3278 | never | - |
| `crates/sfmtool-core (rest)` | 2345 | never | - |
| `crates/sfmtool-core/src (rest)` | 3636 | never | - |
| `crates/sfmtool-core/src/analysis (rest)` | 4126 | never | - |
| `crates/sfmtool-core/src/analysis/adjacency_surfel_normals` | 1237 | never | - |
| `crates/sfmtool-core/src/analysis/alignment` | 4459 | never | - |
| `crates/sfmtool-core/src/analysis/cluster_census` | 2913 | never | - |
| `crates/sfmtool-core/src/analysis/covered_by_finer` | 1006 | never | - |
| `crates/sfmtool-core/src/analysis/image_pair_graph` | 1206 | never | - |
| `crates/sfmtool-core/src/analysis/infinity` | 3055 | never | - |
| `crates/sfmtool-core/src/analysis/observation_adjacency` | 1002 | never | - |
| `crates/sfmtool-core/src/analysis/observation_coverage` | 1083 | never | - |
| `crates/sfmtool-core/src/analysis/pick_images (rest)` | 3994 | never | - |
| `crates/sfmtool-core/src/analysis/pick_images/frame_pair` | 1039 | never | - |
| `crates/sfmtool-core/src/analysis/pick_images/source` | 1106 | never | - |
| `crates/sfmtool-core/src/analysis/pick_images/tests` | 2748 | never | - |
| `crates/sfmtool-core/src/analysis/track_table` | 2611 | never | - |
| `crates/sfmtool-core/src/bench (rest)` | 4258 | never | - |
| `crates/sfmtool-core/src/bench/evaluate` | 2793 | never | - |
| `crates/sfmtool-core/src/bench/fill_surface_gaps` | 2397 | never | - |
| `crates/sfmtool-core/src/bench/fit` | 1717 | never | - |
| `crates/sfmtool-core/src/bench/measurement` | 1150 | never | - |
| `crates/sfmtool-core/src/bench/nearby (rest 1)` | 3187 | never | - |
| `crates/sfmtool-core/src/bench/nearby (rest 2)` | 3269 | never | - |
| `crates/sfmtool-core/src/bench/nearby/find` | 1178 | 2026-11-13 | 929b62f0 |
| `crates/sfmtool-core/src/bench/nearby/source_tests` | 1214 | never | - |
| `crates/sfmtool-core/src/bench/normal (rest)` | 3012 | never | - |
| `crates/sfmtool-core/src/bench/normal/grown_plane (rest)` | 4739 | never | - |
| `crates/sfmtool-core/src/bench/normal/grown_plane/render` | 1270 | never | - |
| `crates/sfmtool-core/src/bench/normal/grown_plane/selected` | 1109 | never | - |
| `crates/sfmtool-core/src/bench/normal/grown_plane/solve` | 1021 | never | - |
| `crates/sfmtool-core/src/bench/normal/masked_plane (rest)` | 4031 | never | - |
| `crates/sfmtool-core/src/bench/normal/masked_plane/surface` | 2870 | never | - |
| `crates/sfmtool-core/src/bench/normal/masked_plane/tests` | 1140 | never | - |
| `crates/sfmtool-core/src/bench/normal/pairwise_flow (rest 1)` | 2393 | never | - |
| `crates/sfmtool-core/src/bench/normal/pairwise_flow (rest 2)` | 2669 | never | - |
| `crates/sfmtool-core/src/bench/patch_file` | 1829 | never | - |
| `crates/sfmtool-core/src/bench/refine_normals` | 1576 | never | - |
| `crates/sfmtool-core/src/bench/search` | 1043 | never | - |
| `crates/sfmtool-core/src/bench/steps` | 3645 | never | - |
| `crates/sfmtool-core/src/bench/tests (own file)` | 8791 | never | - |
| `crates/sfmtool-core/src/bench/tests (rest 1)` | 2761 | never | - |
| `crates/sfmtool-core/src/bench/tests (rest 2)` | 3717 | never | - |
| `crates/sfmtool-core/src/bench/tests/grown_plane_normal` | 2431 | never | - |
| `crates/sfmtool-core/src/bench/tests/masked_plane_colour` | 1126 | never | - |
| `crates/sfmtool-core/src/bench/tests/masked_plane_surface` | 2267 | never | - |
| `crates/sfmtool-core/src/bench/tests/reference_view` | 2512 | never | - |
| `crates/sfmtool-core/src/bench/tests/refine_normals` | 2005 | never | - |
| `crates/sfmtool-core/src/bench/tests/refit_points` | 1067 | never | - |
| `crates/sfmtool-core/src/bench/track` | 1719 | never | - |
| `crates/sfmtool-core/src/bench/track_at_pixel` | 4012 | never | - |
| `crates/sfmtool-core/src/camera (rest)` | 4245 | never | - |
| `crates/sfmtool-core/src/camera/distortion (rest)` | 3245 | never | - |
| `crates/sfmtool-core/src/camera/distortion/kernels` | 1872 | never | - |
| `crates/sfmtool-core/src/camera/distortion/tests` | 4343 | never | - |
| `crates/sfmtool-core/src/camera/image` | 3658 | never | - |
| `crates/sfmtool-core/src/camera/intrinsics` | 4110 | never | - |
| `crates/sfmtool-core/src/camera/mipmap (rest)` | 4753 | never | - |
| `crates/sfmtool-core/src/camera/mipmap/prune` | 1340 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache (rest 1)` | 2294 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache (rest 2)` | 2927 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache/build_tests` | 1128 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache/files` | 1223 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache/tests` | 1276 | never | - |
| `crates/sfmtool-core/src/camera/photograph_cache/tiles` | 1607 | never | - |
| `crates/sfmtool-core/src/camera/refit_intrinsics` | 2555 | never | - |
| `crates/sfmtool-core/src/camera/remap` | 3274 | never | - |
| `crates/sfmtool-core/src/camera/report` | 2103 | never | - |
| `crates/sfmtool-core/src/camera/sampler` | 4359 | never | - |
| `crates/sfmtool-core/src/camera/warp_map` | 2907 | never | - |
| `crates/sfmtool-core/src/features (rest)` | 3947 | 2026-12-21 | 5632b37d |
| `crates/sfmtool-core/src/features/feature_match (rest)` | 4216 | never | - |
| `crates/sfmtool-core/src/features/feature_match/sweep` | 1401 | never | - |
| `crates/sfmtool-core/src/features/kdforest (rest)` | 3517 | 2026-12-21 | 5632b37d |
| `crates/sfmtool-core/src/features/kdforest/constellation` | 2329 | never | - |
| `crates/sfmtool-core/src/features/kdforest/persistent` | 1520 | never | - |
| `crates/sfmtool-core/src/features/optical_flow (rest)` | 3973 | 2026-12-21 | 5632b37d |
| `crates/sfmtool-core/src/features/optical_flow/gpu` | 4138 | never | - |
| `crates/sfmtool-core/src/features/sift (rest)` | 4198 | never | - |
| `crates/sfmtool-core/src/features/sift/files` | 1399 | never | - |
| `crates/sfmtool-core/src/features/sift/gray` | 1058 | never | - |
| `crates/sfmtool-core/src/features/sift/scale_space` | 1143 | never | - |
| `crates/sfmtool-core/src/geometry (rest 1)` | 4186 | never | - |
| `crates/sfmtool-core/src/geometry (rest 2)` | 4770 | never | - |
| `crates/sfmtool-core/src/geometry/absolute_pose` | 1179 | never | - |
| `crates/sfmtool-core/src/geometry/affine_factorization` | 1027 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust (own file)` | 6271 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust (rest)` | 464 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion (rest)` | 4035 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes` | 2924 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust/tests (own file)` | 9583 | never | - |
| `crates/sfmtool-core/src/geometry/bundle_adjust/tests (rest)` | 4031 | never | - |
| `crates/sfmtool-core/src/geometry/epipolar_estimation` | 1204 | never | - |
| `crates/sfmtool-core/src/geometry/estimate_intrinsics` | 1232 | never | - |
| `crates/sfmtool-core/src/geometry/focal_vote (rest)` | 3178 | never | - |
| `crates/sfmtool-core/src/geometry/focal_vote/column_scan` | 2835 | never | - |
| `crates/sfmtool-core/src/geometry/pose_verification` | 1510 | never | - |
| `crates/sfmtool-core/src/geometry/reconstruction_growth (rest)` | 4182 | never | - |
| `crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment` | 1998 | never | - |
| `crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment_at_focals` | 1687 | never | - |
| `crates/sfmtool-core/src/geometry/reconstruction_growth/tests` | 1518 | never | - |
| `crates/sfmtool-core/src/geometry/relative_pose` | 1021 | never | - |
| `crates/sfmtool-core/src/geometry/resect_images` | 4776 | never | - |
| `crates/sfmtool-core/src/geometry/rotation_init` | 1909 | never | - |
| `crates/sfmtool-core/src/geometry/rotation_only` | 4015 | never | - |
| `crates/sfmtool-core/src/geometry/translation_averaging` | 1538 | never | - |
| `crates/sfmtool-core/src/patch (rest 1)` | 2556 | never | - |
| `crates/sfmtool-core/src/patch (rest 2)` | 3083 | never | - |
| `crates/sfmtool-core/src/patch/blur_matched` | 1459 | never | - |
| `crates/sfmtool-core/src/patch/cell_plane_normals` | 1475 | never | - |
| `crates/sfmtool-core/src/patch/cell_registration` | 1361 | never | - |
| `crates/sfmtool-core/src/patch/cloud` | 4529 | never | - |
| `crates/sfmtool-core/src/patch/cluster_refine (rest)` | 4003 | never | - |
| `crates/sfmtool-core/src/patch/cluster_refine/piecewise` | 2364 | never | - |
| `crates/sfmtool-core/src/patch/cluster_refine/tests` | 2084 | never | - |
| `crates/sfmtool-core/src/patch/display_bitmaps` | 1032 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_localize (rest)` | 4361 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_localize/align` | 1058 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_localize/reference` | 1312 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_localize/tests` | 4346 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_subpixel (rest)` | 3493 | never | - |
| `crates/sfmtool-core/src/patch/keypoint_subpixel/tests` | 2403 | never | - |
| `crates/sfmtool-core/src/patch/member_coherence` | 3755 | never | - |
| `crates/sfmtool-core/src/patch/normal_refine` | 2248 | never | - |
| `crates/sfmtool-core/src/patch/observation_reading` | 1239 | never | - |
| `crates/sfmtool-core/src/patch/reference_view` | 3344 | never | - |
| `crates/sfmtool-core/src/patch/self_similarity` | 3796 | never | - |
| `crates/sfmtool-core/src/patch/spawn` | 1184 | never | - |
| `crates/sfmtool-core/src/patch/stored_bitmap` | 3030 | never | - |
| `crates/sfmtool-core/src/patch/surface_render` | 1217 | never | - |
| `crates/sfmtool-core/src/patch/texel_agreement` | 1253 | never | - |
| `crates/sfmtool-core/src/patch/view_selection` | 3823 | never | - |
| `crates/sfmtool-core/src/reconstruction (rest 1)` | 3345 | never | - |
| `crates/sfmtool-core/src/reconstruction (rest 2)` | 3419 | never | - |
| `crates/sfmtool-core/src/reconstruction/add_image_to_tracks` | 3265 | never | - |
| `crates/sfmtool-core/src/reconstruction/add_images` | 1451 | never | - |
| `crates/sfmtool-core/src/reconstruction/bundle_adjust (rest)` | 3506 | never | - |
| `crates/sfmtool-core/src/reconstruction/bundle_adjust/tests` | 3869 | never | - |
| `crates/sfmtool-core/src/reconstruction/colour_model (rest)` | 4451 | never | - |
| `crates/sfmtool-core/src/reconstruction/colour_model/calibrate` | 2546 | never | - |
| `crates/sfmtool-core/src/reconstruction/colour_model/tests (rest)` | 4134 | never | - |
| `crates/sfmtool-core/src/reconstruction/colour_model/tests/own_texels` | 1006 | never | - |
| `crates/sfmtool-core/src/reconstruction/colour_model/tests/response` | 1369 | never | - |
| `crates/sfmtool-core/src/reconstruction/data (rest 1)` | 2764 | never | - |
| `crates/sfmtool-core/src/reconstruction/data (rest 2)` | 2351 | never | - |
| `crates/sfmtool-core/src/reconstruction/data/demo_scene` | 3427 | never | - |
| `crates/sfmtool-core/src/reconstruction/data/patch_surface` | 3917 | never | - |
| `crates/sfmtool-core/src/reconstruction/data/tests` | 3276 | never | - |
| `crates/sfmtool-core/src/reconstruction/edit` | 1732 | never | - |
| `crates/sfmtool-core/src/reconstruction/edited` | 4664 | never | - |
| `crates/sfmtool-core/src/reconstruction/image_readings` | 1201 | never | - |
| `crates/sfmtool-core/src/reconstruction/inconsistent_colour (rest)` | 4248 | never | - |
| `crates/sfmtool-core/src/reconstruction/inconsistent_colour/tests` | 1764 | never | - |
| `crates/sfmtool-core/src/reconstruction/measurement_endpoint` | 2680 | never | - |
| `crates/sfmtool-core/src/reconstruction/move_camera` | 1049 | never | - |
| `crates/sfmtool-core/src/reconstruction/point_correspondence` | 1630 | never | - |
| `crates/sfmtool-core/src/reconstruction/point_subset` | 2101 | never | - |
| `crates/sfmtool-core/src/reconstruction/prune_covered` | 1189 | never | - |
| `crates/sfmtool-core/src/reconstruction/switch_camera_model` | 2488 | never | - |
| `crates/sfmtool-core/src/reconstruction/triangulation (rest)` | 3448 | never | - |
| `crates/sfmtool-core/src/reconstruction/triangulation/points` | 3865 | never | - |
| `crates/sfmtool-core/src/reconstruction/triangulation/retriangulate` | 3425 | never | - |
| `crates/sfmtool-core/src/spherical (rest)` | 4833 | never | - |
| `crates/sfmtool-core/src/spherical/tile_rig` | 2704 | never | - |
| `crates/sfmtool-core/src/web_export` | 2679 | never | - |
| `crates/sfmtool-core/src/workspace (rest)` | 3210 | never | - |
| `crates/sfmtool-core/src/workspace/named_image_lists` | 3597 | never | - |
| `crates/sfmtool-kdf-format/src (rest)` | 4286 | never | - |
| `crates/sfmtool-kdf-format/src/read` | 2029 | never | - |
| `crates/sfmtool-kdf-format/src/validation_tests` | 1387 | never | - |
| `crates/sfmtool-matches-format/src (rest)` | 4699 | 2026-11-13 | 929b62f0 |
| `crates/sfmtool-matches-format/src/tests (rest 1)` | 3458 | never | - |
| `crates/sfmtool-matches-format/src/tests (rest 2)` | 2418 | never | - |
| `crates/sfmtool-matches-format/src/validate` | 1187 | never | - |
| `crates/sfmtool-progress` | 2729 | never | - |
| `crates/sfmtool-py (rest)` | 142 | never | - |
| `crates/sfmtool-py/src (rest 1)` | 2550 | never | - |
| `crates/sfmtool-py/src (rest 2)` | 2647 | never | - |
| `crates/sfmtool-py/src/analysis` | 4313 | 2026-11-13 | 929b62f0 |
| `crates/sfmtool-py/src/bench (rest 1)` | 3778 | never | - |
| `crates/sfmtool-py/src/bench (rest 2)` | 4016 | never | - |
| `crates/sfmtool-py/src/bench/normal` | 1500 | never | - |
| `crates/sfmtool-py/src/fileio (rest 1)` | 2480 | never | - |
| `crates/sfmtool-py/src/fileio (rest 2)` | 2725 | never | - |
| `crates/sfmtool-py/src/flow` | 1095 | never | - |
| `crates/sfmtool-py/src/geometry (rest 1)` | 5022 | never | - |
| `crates/sfmtool-py/src/geometry (rest 2)` | 4568 | never | - |
| `crates/sfmtool-py/src/geometry/bundle_adjust` | 1130 | never | - |
| `crates/sfmtool-py/src/matching` | 2540 | never | - |
| `crates/sfmtool-py/src/patches` | 4844 | 2026-11-13 | 929b62f0 |
| `crates/sfmtool-py/src/progress` | 2100 | never | - |
| `crates/sfmtool-py/src/reconstruction (rest)` | 4584 | never | - |
| `crates/sfmtool-py/src/reconstruction/clone` | 2257 | never | - |
| `crates/sfmtool-py/src/reconstruction/sfmr_reconstruction` | 3015 | never | - |
| `crates/sfmtool-py/src/spatial` | 2037 | never | - |
| `crates/sfmtool-py/src/spherical` | 1015 | never | - |
| `crates/sfmtool-sfmr-format/src (rest)` | 4370 | never | - |
| `crates/sfmtool-sfmr-format/src/colour_model` | 1769 | never | - |
| `crates/sfmtool-sfmr-format/src/read` | 1796 | never | - |
| `crates/sfmtool-sfmr-format/src/tests (rest 1)` | 4550 | never | - |
| `crates/sfmtool-sfmr-format/src/tests (rest 2)` | 3397 | never | - |
| `crates/sfmtool-sfmr-format/src/tests/colour_model` | 1986 | never | - |
| `crates/sfmtool-sfmr-format/src/tests/measurements` | 1368 | never | - |
| `crates/sfmtool-sfmr-format/src/tests/patch_surface` | 1581 | never | - |
| `crates/sfmtool-sfmr-format/src/types` | 1376 | never | - |
| `crates/sfmtool-sfmr-format/src/verify` | 1800 | never | - |
| `crates/sfmtool-sfmr-format/src/write` | 2128 | never | - |
| `crates/sfmtool-sfmr-patch-format` | 1558 | never | - |
| `crates/sfmtool-sift-format` | 2460 | never | - |
| `scripts (rest 1)` | 3566 | never | - |
| `scripts (rest 2)` | 3684 | never | - |
| `scripts (rest 3)` | 3567 | never | - |
| `scripts/bench_bars` | 1137 | never | - |
| `scripts/kdf_constellation_progressive_eval` | 2233 | never | - |
| `scripts/reference_view` | 2266 | never | - |
| `scripts/track_at_pixel (rest)` | 4154 | never | - |
| `scripts/track_at_pixel/anchors` | 2171 | never | - |
| `scripts/track_at_pixel/candidates` | 2434 | never | - |
| `src/sfmtool (rest 1)` | 3380 | never | - |
| `src/sfmtool (rest 2)` | 3756 | never | - |
| `src/sfmtool (rest 3)` | 3119 | never | - |
| `src/sfmtool/_commands (rest 1)` | 4586 | never | - |
| `src/sfmtool/_commands (rest 2)` | 4665 | never | - |
| `src/sfmtool/_commands/estimate_intrinsics` | 1221 | never | - |
| `src/sfmtool/_video_frames` | 1079 | never | - |
| `src/sfmtool/analyze` | 2715 | never | - |
| `src/sfmtool/camrig` | 1921 | never | - |
| `src/sfmtool/colmap` | 2581 | never | - |
| `src/sfmtool/compare` | 1269 | never | - |
| `src/sfmtool/feature_match` | 2362 | never | - |
| `src/sfmtool/merge` | 1475 | never | - |
| `src/sfmtool/motion` | 2276 | never | - |
| `src/sfmtool/rig` | 1410 | never | - |
| `src/sfmtool/sift` | 1401 | never | - |
| `src/sfmtool/strips` | 1817 | never | - |
| `src/sfmtool/visualization` | 2969 | never | - |
| `src/sfmtool/xform (rest)` | 4834 | never | - |
| `src/sfmtool/xform/_arg_parser` | 1145 | never | - |
| `tests (rest 1)` | 4370 | never | - |
| `tests (rest 2)` | 3861 | never | - |
| `tests (rest 3)` | 4431 | never | - |
| `tests (rest 4)` | 4323 | never | - |
| `tests (rest 5)` | 4355 | never | - |
| `tests/camrig` | 2092 | never | - |
| `tests/conftest` | 2010 | never | - |
| `tests/matching` | 3166 | never | - |
| `tests/patch (rest 1)` | 3620 | never | - |
| `tests/patch (rest 2)` | 3567 | never | - |
| `tests/rig` | 2386 | never | - |
| `tests/rust_bindings (rest)` | 4379 | never | - |
| `tests/rust_bindings/analysis (rest 1)` | 2540 | never | - |
| `tests/rust_bindings/analysis (rest 2)` | 2613 | never | - |
| `tests/rust_bindings/bench (rest)` | 4943 | never | - |
| `tests/rust_bindings/bench/test_bench_rust_bindings` | 2017 | never | - |
| `tests/rust_bindings/fileio` | 4804 | never | - |
| `tests/rust_bindings/geometry (rest 1)` | 3854 | never | - |
| `tests/rust_bindings/geometry (rest 2)` | 3334 | never | - |
| `tests/rust_bindings/geometry (rest 3)` | 3848 | never | - |
| `tests/rust_bindings/geometry/test_bundle_adjust_rust_bindings` | 1746 | never | - |
| `tests/rust_bindings/matching` | 2664 | never | - |
| `tests/rust_bindings/patches` | 2518 | never | - |
| `tests/rust_bindings/reconstruction (rest 1)` | 2867 | never | - |
| `tests/rust_bindings/reconstruction (rest 2)` | 2347 | never | - |
| `tests/rust_bindings/reconstruction/test_edited_reconstruction_rust_bindings` | 1299 | never | - |
| `tests/rust_bindings/reconstruction/test_sfmr_reconstruction_rust_bindings` | 1060 | never | - |
| `tests/rust_bindings/spatial` | 1827 | never | - |
| `tests/sift` | 1928 | never | - |
| `tests/test_estimate_intrinsics` | 1218 | never | - |
| `tests/test_merge` | 1000 | never | - |
| `tests/test_named_image_list_cli` | 1035 | never | - |
| `tests/test_pick_images_command` | 1291 | never | - |
| `tests/test_undistort` | 1089 | never | - |
| `tests/xform (rest 1)` | 3433 | never | - |
| `tests/xform (rest 2)` | 3396 | never | - |
| `tests/xform (rest 3)` | 3498 | never | - |

## Slow tests examined

| Test | Seconds | Measured by | Examined | Commit | Outcome |
|---|---|---|---|---|---|
| `bench::tests::stored_bitmap::a_viewer_spin_and_resize_then_commit_store_the_render_of_the_frame_they_store` | 60 | CI test-linux-rust, over 60 s | 2026-11-13 | 929b62f0 | meets the standard |
| `bench::tests::stored_bitmap::a_viewer_tilt_then_commit_stores_the_render_of_the_frame_it_stores` | 60 | CI test-linux-rust, over 60 s | 2026-11-13 | 929b62f0 | meets the standard |
| `bench::tests::stored_bitmap::refine_normals_stores_the_render_of_the_frame_it_stores` | 60 | CI test-linux-rust, over 60 s | 2026-11-13 | 929b62f0 | finding "Run the refine-normals stored-bitmap test on a working grid the size of the patch" |
| `tests/test_camera_config_cli.py::test_solve_uses_camera_config` | 84.68 | local pytest, loaded machine (10.0 s alone) | 2026-12-21 | 5632b37d | finding "Extract the seoul_bull SIFT once for the CLI solve tests, and cap its features" |
| `tests/test_solve.py::test_solve_incremental` | 75.92 | local pytest, loaded machine (6.9 s alone) | 2026-12-21 | 5632b37d | finding "Extract the seoul_bull SIFT once for the CLI solve tests, and cap its features" |
| `tests/test_strips_photographs.py::test_compare_strips_say_when_they_decode_photographs_again` | 97.07 | local pytest, loaded machine (14.3 s alone) | 2026-12-21 | 5632b37d | finding "Make the photograph-cache test of compare --strips evict with a larger budget and skip the overview's NCC pool" |

## Test-coverage gaps examined

| File | Coverage | Missed lines | Codecov commit | Examined | Outcome |
|---|---|---|---|---|---|
| `crates/sfm-explorer/src/dock.rs` | 65.63 | 465 | c91a6de7 | 2026-12-21 | finding "Test the Scene panel's requests as the dock applies them" |
| `crates/sfm-explorer/src/viewer_3d/input.rs` | 66.13 | 212 | c91a6de7 | 2026-12-21 | finding "Test the 3D viewer's modifier and button navigation bindings" |
| `crates/sfmtool-kdf-format/src/read.rs` | 88.00 | 159 | c91a6de7 | 2026-12-21 | finding "Test the .kdf reader's refusals at open: ZIP layout, limits, digests, frame offsets", finding "Test the `.kdf` metadata validation's refusals, and the lazy reads' refusals and digest mismatches" |
