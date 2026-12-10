# Spec audit — 2026-12-08

**Sample:** 29 of 261 specs read against their code (budget N = 10 drawn, plus 19 read regardless of the draw). Seed `7690`; the pool was the never-audited specs (191 candidates). Every finding was checked against `main` at `a48df558` (#1553). Corpus-wide mechanical checks below cover all 261 (227 standing specs outside `drafts/` and `research/`).

Drawn at random (10): `core/bench/nearby-tracks-measurements.md`, `cli/automation/explorer-call-command.md`, `core/camera/camera-model-registry.md`, `core/bench/fill-surface-gaps-measurements.md`, `cli/reconstruction/xform/find-points-at-infinity.md`, `core/camera/mipmaps.md`, `cli/other/version-command.md`, `core/features/lazy-kdforest-query-measurements.md`, `core/bench/patch-file.md`, `cli/reconstruction/xform/select-points-command.md`.

Included regardless of the draw (19):

- **Format specs with a check-6 hit, or rewritten by the fix round of 2026-12-07/08 (#1500–#1557):** `sfmr-file-format`, `camrig-file-format`, `kdf-file-format`, `matches-file-format`, `sift-file-format`, `sfmtool-camera-models`, `sfmr-patch-file-format`, `archive-container`, and `format-versions` (read as claims about the tree). `sfmr-file-format.md` (4,533 lines) was read in full only in the sections the fix round rewrote; the rest of it got the check-6 scan.
- **Specs whose code changed materially since 2026-11-14** (277 commits): `core/bench/fill-surface-gaps.md` and `gui/edits/fill-surface-gaps.md` (new, #1549 and #1553), `gui/interaction-rules.md` (G3 changed by #1515), `core/numeric.md` (new), `core/reconstruction/batch-triangulation-api.md`, `gui/measurement-view.md`, `gui/track-table.md`, `workspace/workspace.md`, `core/camera/view-region-pyramids.md` (new) and `core/camera/photograph-cache.md` (read on 2026-11-14 at an earlier design).

Not read, though their code changed as much: `gui/mcp-server.md` (36 commits; omitted for the second run in a row and still owed a run of its own), `gui/scene-graph.md`, `gui/background-tasks.md`, `gui/multi-panel-image-browser.md`, `gui/track-view.md`, `core/bench/{refine-normals,editable-track,masked-plane-normal}.md`, `core/reconstruction/patch-surface.md` and `python-bindings.md`. The mechanical checks cover them; nothing below says they are consistent.

**Who did what.** Sixteen Fable subagents each read one to four of the sampled specs against the code and returned the sections below. Four Opus subagents ran the corpus-wide checks (defaults; duplicate prose and coverage; shape, openings, residue and exception phrases; links, anchors, README rows and draft pairing), and the Opus shape agent also triaged the 2026-11-14 shortlist. The coordinating Fable session drew the sample, checked the previous report's open items, and opened the spec and code lines of 18 findings before they went in: every Top priority and each "update code" item it rests on. Findings a reader could not show with a line are in § "Dropped for lack of evidence" at the end, not in the sections.

Non-goals and deferral entries checked in the sampled specs: **88**, 6 stale (`find-points-at-infinity.md` 2, `workspace.md` 2, `mipmaps.md` 1, `measurement-view.md` 1). Defaults and stated constants checked by the deep readers: about 290, 3 wrong (all in `workspace.md`). Corpus-wide, 94 standing specs have a `Non-goals` heading and 49 use deferral language.

`reports/2026-11-14-spec-audit.md` is retired with this report. Its findings were resolved except the minor and decision-grade ones, which are in [§ "Carried from the 2026-11-14 audit"](#carried-from-the-2026-11-14-audit) with the list of specs it and the earlier audits read.

## Mechanical findings

### 1. Documented defaults vs actual defaults

Script keyed on spec → owning command or struct → parameter, reading tables, prose and fenced code against `impl Default`, constants, `#[pyo3(signature)]`, Click `default=` and the `xform/_arg_parser.py` keys.

| | count |
|---|---|
| specs scanned / with ≥1 extracted default | 244 / 123 |
| (spec, param) pairs extracted | 978 |
| matched to a code default | 656 |
| agree after normalising | 515 |
| binding `=None` deferring to the Rust default (not compared) | 84 |
| no code found by owner lookup | 322 |
| candidate mismatches | 57 |
| **verified mismatches** | **0** |

All 57 candidates were false positives once both sides were opened (wrong owner; a code value that is a named constant or expression; the same value spelled differently; a call-site example; an MCP tool's own default differing from the binding's by design). About 150 more rows were compared by hand: every parameter table of `core/bench/{grown-plane-normal, masked-plane-normal, refine-normals, refit-points, editable-track, depth-layers, far-field-sweep, distance-range}.md`, `core/patch/{keypoint-subpixel-refinement, patch-cloud, reference-view}.md`, `core/reconstruction/patch-surface.md`, and the `xform`, `refine-normals`, `web-export` and `pick-images` command specs. All agree. The 2026-11-14 `coeffs` fix holds. The three wrong defaults this run found are in prose and an example in `workspace.md`, which the script does not key (see that section).

One defect found on the way: in four parameter tables a blank line after the `sampler` row ends the Markdown table, so the rows after it render as plain text: `core/patch/keypoint-subpixel-refinement.md:335`, `core/patch/patch-keypoint-localization.md:573`, `cli/reconstruction/xform/localize-keypoints-command.md:175`, `cli/reconstruction/xform/refine-keypoints-command.md:105`. The hidden values are right. Delete the blank lines.

Not checked: the 322 pairs with no owner the script could key (dotted sub-fields, UPPER_CASE constant rows, viewer settings, prose-only defaults).

### 2. Duplicate prose between spec and code

Normalised lines of at least 50 characters shared between a standing spec and a comment or docstring:

- **Prose only (outside the spec's code fences): 88 file pairs, 106 lines**, against 80 pairs and 115 lines on 2026-11-14. Flat. The largest pair is `core/bench/editable-track.md` ↔ `bench/steps.rs`, 4 lines (was 7).
- **With the spec's fenced code counted: 181 pairs, 401 lines.** 295 of them are doc comments copied into a spec's ` ```rust ` interface block with the signatures: `gui/background-tasks.md` ↔ `background/mod.rs` (15), `gui/operation-progress.md` ↔ `sfmtool-progress/src/lib.rs` (13), `core/camera/photograph-cache.md` (11), `core/patch/patch-cloud.md` (11), `core/reconstruction/batch-triangulation-api.md` (10), `gui/camera-intrinsics.md` ↔ `state.rs` (10). The top five were opened: each is the interface block, not a comment re-deriving the spec's argument, so none is a third-copy finding. Nothing checks those blocks against the code.

The line-identity scan misses paraphrase. The deep readers found paraphrased third copies in more than half of the sampled specs, about 650 comment lines in all; the largest are `photograph_cache.rs` (157 lines in four doc comments, with three comments already wrong), `reconstruction/triangulation/point_or_bearing.rs` (96), `numeric.rs` (91), `bench/fill_surface_gaps.rs` (68), `mipmap/{tile,build}.rs` (63), `bench/patch_file.rs` (45), `camera/intrinsics/registry.rs` (42, with one wrong statement) and `sfmtool-py/build.rs` (28).

### 3. Spec shape (`specs/core/`, 115 specs)

- **No ` ```rust ` block: 23.** Ten are measurements files. The other 13: `analysis/{cluster-census, image-pair-graph, keypoint-reach, source-clusters}`, `camera/sfmtool-fisheye-kernels`, `features/{flow-based-matching, gpu-optical-flow}`, `geometry/{reconstruction-growth, translation-averaging}`, `patch/{cluster-patches, cluster-warp-consistency, keypoint-localization-search-cache}`, `spherical/photometric-subsets-ransac`.
- **First ` ```rust ` block past halfway: 9** — the eight of 2026-11-14 plus `features/cluster-selection` (63%).
- **The shortlist is now triaged against failure 2** (it was not on 2026-11-14). Each of the 22 specs was opened. **One fails: `core/geometry/translation-averaging.md`.** None of its four function names appears before the Binding section at line 202 (81% through), after about 180 lines of objective, null-space and reweighting derivation, and it has no Rust signature; its opening says there are "three separate calls" without naming them. Four meet it weakly: `features/gpu-optical-flow.md` never says how to build a `GpuFlowContext`; `features/sift.md` puts its detect/extract API (line 516) after 150 lines of SIMD and tiling notes; `geometry/rotation-init.md` first names `rotation_init` at line 182; `patch/member-coherence-validation.md` puts its Rust entries (line 599) after the 500-line decision rule. The other 17 convey the interface by a named binding, a Python signature or an option table before any derivation.
- **Work-order residue:** 181 grep hits (17 headings, 164 body), nearly all acquitted (algorithm stages, format-version migration, "an image that no longer exists"). No standing spec carries a `**Status:**` line. Real residue outside the sampled specs:

  | spec:line | quote | replacement |
  |---|---|---|
  | `gui/viewport-hud.md:12–40, 279–281` | "## Motivation … Every control that used to sit in the View menu"; "**Moved to the HUD** — all twelve former View-menu controls" | "The HUD holds every display control of the 3D viewport; the menu bar holds only File." |
  | `core/patch/cluster-patches.md:48–50, 95–97, ~220` | "## Decision: staged artifacts, one format" / "Two shapes were considered:"; "## Format: two new `.matches` sections"; "v1:" | "## Why matching and refinement are separate steps"; "## The `clusters/` and `cluster_patches/` sections" |
  | `core/spherical/per-spherical-tile-source-stack.md:675–680` | "spec lands separately when implementation starts" | delete, or name the consumers that exist |
  | `core/patch/candidate-track-spawning.md` (opening) | "nothing in the repo calls it yet … Two callers are intended." | "No caller in the repository uses it; its tests and binding exercise it." |
  | `core/patch/cluster-warp-consistency.md:90, 96` | "### Model limits (accepted for v1)" | "### Model limits" |
  | `gui/goto-point.md:44` | "The **Go** menu is new. The menu bar previously held only **File**" | "The Go menu holds the viewer's app-global navigation." |
  | `gui/action-log.md:127–130, 672` | "now shows in the status line …, where before only its success did"; "no longer compose their own messages" | "The status line shows a refused MCP action as a failed entry"; "compose no messages of their own" |
  | `gui/background-tasks.md:867, 1627` | "where they used to return nothing"; "It used to read …" | "return a `Result`"; delete |
  | `gui/user-experience.md:158` | "counters that used to be burned in there … now live in" | "are in the HUD's Debug section" |
  | `core/patch/sift-to-patch-reconstruction.md:135`, `core/geometry/estimate-intrinsics.md:160`, `core/patch/patch-view-selection.md:317`, `gui/saving.md:607`, `formats/sfmr-file-format.md:644` | "no longer …", "previously …" | the present-tense statement of the same fact |

### 4. Opening paragraphs

All 261 openings were extracted and read as a list. 62 are flagged mechanically, most for a backticked command or a draft's "Amends" link, which are fine. Every opening rewritten by the fix round passes. The standing specs whose opening fails on reading, ranked by how lost a cold reader would be:

| spec | opening (start) | failure |
|---|---|---|
| `core/patch/candidate-track-spawning.md` | "Given reconstructed points with patch frames, spawn **candidate tracks** at chosen in-plane offsets from those parents: …" | repo terms as common usage; imperative; never says what it is for |
| `core/reconstruction/triangulation-rules.md` | "One batched operation that reads every point of a track set from its own observations at one geometry and decides, per track, …" | "track set", "at one geometry", "bearing" undefined; no subject |
| `gui/edits/retriangulate-point.md` | "Two actions that re-solve structure at a geometry somebody else decided: …" | does not say what retriangulating is or why a person would do it |
| `core/analysis/observation-coverage.md` | "Several per-image decisions need to know **which parts of an image are already accounted for by reconstructed tracks**: spawning new candidate tracks should …" | justified by consumers that do not exist: only its module, tests and binding reference `observation_coverage` |
| `core/analysis/observation-adjacency-graph.md` | "Several per-point operations need to know **which reconstructed points are next to each other on the imaged surface**: surfel-normal estimation…, duplicate-point collapse…, aliased-track repair…" | same: only `adjacency_surfel_normals.rs` calls `build_observation_adjacency`; the other two operations do not exist |
| `core/camera/view-region-pyramids.md` | "When a patch kernel renders a view's tile, it reads a few hundred to a few thousand pixels …" | passes for three sentences, then 34 lines listing callers and symbols (see its section) |
| `gui/edits/prune-covered-observations.md` | "One action that hands a reconstruction's coarse evidence over to the finer features that supersede it: …" | figurative; never says plainly what is removed and why |
| `core/camera/sfmtool-fisheye-kernels.md`, `sfmtool-pinhole-kernels.md` | "A fisheye camera whose radial map is a monotone cubic B-spline correction … — these are the kernels that project, unproject and differentiate it." | a fragment; who uses the kernels is given only by a link |
| `core/camera/projection-jacobian.md` | "The analytic derivative of the forward projection, so gradient-based optimizers … stop finite-differencing through the camera model." | describes a change; a fragment |
| `core/geometry/pose-verification.md` | "Find the cameras in a finished reconstruction whose poses are wrong, and repair them, …" | the second sentence's "The screens" is never defined |
| `core/geometry/rotation-init.md` | "Far-field rotation initialization poses a first handful of cameras on captures whose parallax is too weak to seed any other way…" | repo terms ("seed", "posed core"); does not say who calls it |

No replacement sentences are proposed here: a replacement needs the code read. Land each rewrite in its own PR (failure 1), written by someone who has read that spec's code.

### 5. Coverage both ways, links and index rows

- **Specs never cited from code:** 27 of 227 standing specs (was 44 of 201): 20 CLI command specs and 7 measurements files, both expected. No other spec is uncited; the 2026-12-08 fix holds.
- **Links:** 6,843 relative links in 294 Markdown files (specs, skills, reports, AGENTS.md, CONTRIBUTING.md, README.md, the PR template). **Broken anchors: 10**, all in standing specs, all hand-checked:
  - `#pairing-the-images` (6 links: `cli/reconstruction/align-command.md:32`, `compare-command.md:27`, `xform/xform-command.md:1275`, `core/analysis/reconstruction-alignment.md:181`, `gui/scene-graph.md:1385`, `python-bindings.md:650`). The heading is "Pairing the images (`image_pairing.rs`)", so the anchor is `#pairing-the-images-image_pairingrs`.
  - `#--drop-image-adjustments-parametersnamename-camerasij` (3 links: `core/reconstruction/drop-image-adjustments.md:41`, `switch-camera-model.md:448`, `gui/edits/bundle-adjust.md:91`). The heading at `xform-command.md:503` has no space before `[,cameras`, so the anchor has no hyphen there.
  - `core/spherical/spherical-tiles-rig.md:134` → `#set_patch_size`: no such heading.

  Broken file targets: 2, both `foo` placeholders in `specs/TEMPLATE.md:61,111` (put them in code spans). Spec paths cited from code: about 990, 0 dead. `tests/test_spec_links.py` checks file paths and not `#fragments`, which is why the ten anchors pass CI; extending it to fragments would hold them.

  > _Status (2026-12-09): **Done** — `tests/test_spec_links.py` now checks every `#fragment` of a relative link into a Markdown file against that file's GitHub heading anchors and HTML `id`/`name` anchors, over specs, skills, reports, AGENTS.md, CONTRIBUTING.md, README.md and the PR template, and its file check walks the same files. The ten anchors are fixed (`#pairing-the-images-image_pairingrs`, `#--drop-image-adjustments-parametersnamenamecamerasij`, and `#api` for `set_patch_size`), and `drafts/patch-footprint-selection-measurements.md` opens with `**Status:** Draft.` The two `TEMPLATE.md` `foo` links are **Declined**: they sit inside HTML comments, which GitHub does not render and the test skips, and line 111 is the template's example of the relative-link form it asks for; `skills/audit-specs/SKILL.md` check 5 now says links are counted as the test counts them. Branch `fix-1208-15-spec-link-anchors`._
- **README index rows:** 18 READMEs; 0 specs without a row, 0 rows without a file.
- **Draft pairing:** 16 amendment and open-question drafts, 19 draft ↔ spec pairs, 0 links missing in either direction. One draft does not open with `**Status:** Draft`: `drafts/patch-footprint-selection-measurements.md`.
- **Documented exceptions** (STANDARDS § "A convention has no documented exceptions"): 35 "the exception" / "exempt" hits outside STANDARDS and the drafts; 8 document an exception to a rule, 3 of those by wording only. See the carried section.
- **Code surfaces citing no spec:** see **Code without specs** below.

### 6. Format-spec independence (all `specs/formats/`, every run)

Outbound links and identifier hits are counted outside any heading named Implementations. The 2026-11-14 counts did not make that split, so only the findings column is comparable.

| file | outbound links | identifier hits | findings (was) | verdict |
|---|---:|---:|---:|---|
| archive-container.md | 0 | 0 | 0 (0) | clean on failure 6; one wrong container rule (digest column byte order) |
| archive-io-crate.md | 14 | 108 | 0 (0) | crate spec; code names are its subject. Acquit |
| colmap-interop.md | 11 | 1 | 0 (0) | crate spec for formats COLMAP defines. Acquit |
| format-versions.md | 7 | 1 | 0 | a rule spec, not a format definition. Acquit |
| camrig-file-format.md | 2 | 1 | 1 (4) | § "`spherical_tiles` rigs" is clean; § Format versions names readers, an error variant and constants |
| kdf-file-format.md | 4 | 2 | 2 (1) | § Format versions as camrig; one sentence on this library's ZIP reader |
| matches-file-format.md | 7 | 1 | 5 (1) | § Format versions as camrig; three writer names; one definition by link (image name order); no stray-entry rule |
| sfmr-file-format.md | 14 | 26 | 12 (16) | one deferred definition left (the self-similarity ellipse and score windows); names in § Format versions and eight other places; Implementations is 533 lines |
| sfmr-patch-file-format.md | 0 | 0 | 0 | stands alone |
| sfmtool-camera-models.md | 2 | 0 | 0 (0) | background links; one mild implementation claim; a "Beta" note that contradicts the version rule |
| sift-file-format.md | 3 | 1 | 1 (0) | names kept under Implementations, the form the others should follow; one function name; one inline "not yet" |
| sift-file-format-measurements.md | 0 | 1 | 0 (0) | measurements companion. Acquit |

The shared pattern: `camrig`, `kdf`, `matches` and `sfmr` each name the reader functions, an error variant, "the Python bindings raise as `OSError`", the version constants and a `types.rs` link inside § Format versions. `format-versions.md` § "How a format spec presents its versions" could say that the section holds the versions, the rule and the message text, and that the names go under Implementations, as `sift-file-format.md` does.

Every 2026-11-14 check-6 status line was re-checked against the specs and the format crates and holds.

## Sampled specs

### specs/core/bench/nearby-tracks-measurements.md
**Summary:** Three measurements behind `find_nearby_tracks`: parity with the harness's Python loop, the cost of building bench tracks, and how often built tracks repeat. Every decision it argues for is the value in the code, and every figure `nearby-tracks.md` cites from it agrees.
**Implementing code:** `crates/sfmtool-core/src/bench/nearby/find.rs` (`BenchTrackOptions` default :130–137, `NearbyTrackOptions` default :177–199); `nearby/candidate.rs:369` (`SAME_SIGHTING_PX`); `scripts/track_at_pixel/{anchors.py,harness.py,dataset.py}`.
**Inconsistencies:**
  - Lines 17, 32 ("the two checked-in ground truths") vs `test-data/images/*/` and `scripts/track_at_pixel/dataset.py:35–38`: six ground-truth files in four datasets are checked in now. Spec stale: name the two files measured.
  - Line 32 ("Kerry Park's 3903" queries) vs `track-at-pixel.md:399–400`, `refit-points.md:508` and `scripts/track_at_pixel/README.md:262` (3767 for the same file name). The file does not say which state of the ground truth it measured. Add the measured file's point and query counts.
**Third copies:** none.
**Opening:** Passes (the 2026-12-08 rewrite holds).
**Shape / prose:** no findings.
**Checked:** Defaults 9 (0 wrong). Non-goals/deferrals 0.
**Recommendation:** update spec — name the measured files and their counts.
**Unclear / incorrect / suspicious:** none.

### specs/core/features/lazy-kdforest-query-measurements.md
**Summary:** The evidence for the `.kdf` storage layout, the writer's block and chunk sizes, the leaf size, the cache structure and the read path. Every default it argues for is the value in the code, and every script, test, JSON file and anchor it names exists. Four figures do not follow from the file's own tables; two of them are repeated in the design spec.
**Implementing code:** `crates/sfmtool-kdf-format/src/types.rs:157–167` (`KdfWriteOptions`), `:235–248` (`KdfOpenOptions`); `cache.rs:169–189`; `read.rs:20–75,169–172`; `crates/sfmtool-core/src/features/kdforest/mod.rs:117–122`; `scripts/benchmark_kdf_layouts.py`; `kdf-default-2026-09-12.json`, `kdf-leaf-size-2026-09-11.json`.
**Inconsistencies:**
  - Lines 338–340, and `lazy-kdforest-query.md:514–515`, vs the table at 297–300 and `kdf-default-2026-09-12.json`: the 2 KiB default is said to cost "2.8% more file and roughly twice the open time of the 4–8 KiB range". The table gives 1.6% (vs 4 KiB) and 2.4% (vs 8 KiB), and open times of 1.45× and 1.65×. 2.8% is the gap to 16 KiB and 2× the gap to 64 KiB. Correct both specs.
  - Lines 45–50 (axes table: 20 trees, 32-D and 128-D float data, an HDD, 8 workers) vs lines 695–702 ("Not yet measured": twenty trees, `float32`, any second machine). The table is the original plan (`scripts/benchmark_kdf_layouts.py:45`, "per the plan"). Cut it down to what was run (failure 5).
  - Lines 152–155 and `lazy-kdforest-query.md:503–504` ("a budget a third the size") vs line 160: the data show 256 MiB against 1 GiB, a quarter. "A third" is inferred from the 3.3× file ratio.
  - Lines 639–640 ("the crossover is … about fifty at 9.6M") vs the table at 629–633: 13–19 s then 0.37 s an image against 0.22 s then 0.57 s gives 64 to 94 images.
  - Lines 404–405 ("Leaf 128 … has the widest timing range under a pressured cache") vs `kdf-leaf-size-2026-09-11.json`: at 64 MiB leaf 8 spans 73 ms and leaf 128 spans 42 ms. True only among leaves 32–128.
**Third copies:** none for this file. `types.rs:169–185` holds the reasons for the `max_address_map_bytes` and `max_compressed_bytes` defaults, which neither KDF spec gives.
**Opening:** Passes.
**Shape / prose:** Failure 7: line 283 "Two costs remain and pull in opposite directions" → "Two costs remain, and one rises as the other falls"; line 639 "loses once a rebuild has paid for itself" → "is slower in total once enough images have arrived to recover the rebuild's start-up time".
**Checked:** Defaults 18 (0 wrong). Non-goals/deferrals 6 (0 stale). Named scripts 6, tests 2, JSON 3: all exist.
**Recommendation:** update spec — the code is right. Correct the 2.8% / twice figure first, since the design spec gives it as the cost of the default.
> _Status (2026-12-09): **Done** — both specs give the 2 KiB default's cost as 1.6% more file than 4 KiB blocks and 2.4% more than 8 KiB (and, in the measurements, 1.45 and 1.65 times their open time from the per-block-digest table), and the shared corpus's full-speed budget as a quarter of tree-local's (256 MiB against 1 GiB); the crossover is 64 to 94 images beyond the first at 9.6M, worked from the table, with the 630k run's figures from #421's commit message behind "about three"; the leaf 128 sentence gives its 42 ms range at 64 MiB as the widest of leaves 16–128, with leaf 8's 73 ms wider; the axes table lists only what was run; the two Failure 7 sentences are reworded. On the Unclear items: the 24 s and 0.47 s whole-image times are marked as measured before the 2026-09-11 access-path revision on a 4 KiB-block file with one digest per block, and the 4.12 s and 3.77 s as later runs, with no run isolating the cause; a paragraph in § "How the measurements are taken" says which runs read 694,320, 570,889 (= 547,651 + 23,238) and 696k `dino_dog_toy` descriptors and that neither the scripts nor the JSON files record which feature directory, SIFT settings or limit each run read. The reasons for the `max_address_map_bytes` and `max_compressed_bytes` defaults moved from `types.rs` into `lazy-kdforest-query.md` § "Why the defaults are what they are", with the compressed row map's size taken from the measured 0.0328 GB at 9.7 M features (about 119 M features at 384 MiB, where the comment said about 112 M); the struct doc is cut to its contract and a link; branch `fix-1208-11-small-spec-facts`._
**Unclear / incorrect / suspicious:** Line 644–645 gives 24 s for a whole image at 256 MiB, where lines 326 and 432 give 4.12 s and 3.77 s for the same workload and budget; the section has no code-state line. `dino_dog_toy` is 694,320 descriptors at line 117, 570,889 at 390 and "696k" at 654, unexplained.

### specs/cli/automation/explorer-call-command.md
**Summary:** `sfm explorer-call`: its options, the check steps, the catalog comparison with the running viewer, output, exit statuses and batch mode. Options, defaults, step order, refusal texts and exit statuses match the code. Two names the spec gives for viewer tool fields do not exist.
**Implementing code:** `src/sfmtool/_commands/explorer_call.py`; `crates/sfmtool-py/src/explorer.rs` (`tool_catalog`, `validate_tool_call`); `crates/sfm-explorer/src/mcp/{call_check.rs,server.rs,tools.rs,read.rs,write.rs}`; `tests/test_explorer_call_command.py`.
**Inconsistencies:**
  - Line 147 vs `crates/sfm-explorer/src/mcp/tools.rs:853`: `screenshot` returns the widget listing "with `include_widgets`". The argument is `widgets`; `include_widgets` occurs nowhere else in the tree, and a call with it is refused. Spec wrong.
  - Line 58 (`--field` example `track.0.camera_image`) and the Click help at `explorer_call.py:92` vs `mcp/read.rs:787–795`: a `get_point` track row has `camera_image_index`, `name`, `xy`, `reproj_error`. The example exits 1. `tests/test_explorer_call_command.py:218–234` passes only because its fake reply has that key. Fix spec and help text (`track.0.name`).
  - Lines 173–175 (what the command loads) vs `explorer_call.py:16`: the module imports `DEFAULT_MCP_PORT` from `_commands/explorer.py`, so running `explorer-call` loads another command's module.
  - Line 155 (status 4 when "what answered is not one") vs `explorer_call.py:448,497`: a JSON body with neither `error` nor `result`, or a `tools/list` result with no `tools`, raises an uncaught `KeyError`. Spec right; code should raise `_NoEndpoint`.
  - Lines 159–169 vs `explorer_call.py:194,310–314`: a `--batch` line that is not a JSON object also stops the whole batch before any call. Add a sentence.
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** Failure 7 at line 115, "offers two ways on" → "names two remedies" (also `mcp/write.rs:273`).
**Checked:** Defaults 17 (0 wrong). Non-goals/deferrals 4 (0 stale).
**Recommendation:** update spec for lines 58, 147, 159–169; update code — STANDARDS § "Importing sfmtool and sfm loads only what is used": move the port constant out of the `explorer` command module (or export the Rust `DEFAULT_MCP_PORT`, `crates/sfm-explorer/src/cli.rs:20`, through the binding, which removes the hand-kept copy); and catch the `KeyError`.
**Unclear / incorrect / suspicious:** Lines 137–138 give the 600 s request limit the reason "a few tools answer only on a later frame", but `server.rs:61` (`APPLY_TIMEOUT`, 10 s) bounds every call. Under `--validate-tool-names-only`, the refusal for an unknown tool points at `--list-tools` (`explorer_call.py:217,373`), which prints this build's catalog, not the viewer's.

> _Status (2026-12-09): **Done** — the spec names `screenshot`'s `widgets`; the `--field` example in the spec and `--help` is `track.0.name`, the test's stand-in reply has a real `get_point` track row's fields and reads the example from `--help`, and `get_point_takes_both_id_shapes` checks the viewer sends those fields; `sfm_explorer::DEFAULT_MCP_PORT` is exported through the binding as `sfmtool.explorer.DEFAULT_MCP_PORT`, which `sfm explorer` and `sfm explorer-call` both use, so the Python copy is gone and neither command module imports the other, and `test_no_command_module_imports_another_command_s_module` checks that for every command; a reply with neither `result` nor `error`, a `tools/list` result with no list of tools and a `tools/call` result that is not an object exit with status 4, with tests; the spec says a `--batch` line that is not a JSON object stops the batch; "names two remedies" in the spec and `write.rs`; the spec and the code comment say the viewer's ten-second apply timeout bounds a call and the 600 s limit is for an endpoint that never answers; under `--validate-tool-names-only` a tool with no close name is refused with the viewer's tool count instead of a pointer to `--list-tools`. Branch `fix-1208-09-explorer-call-spec`._

### specs/core/camera/camera-model-registry.md
**Summary:** Why the wire type `SfmrCamera` and the computation type `CameraModel` are separate, and how one `camera_models!` table generates both conversions. The model table (15 variants, 13 fixed-arity, 2 custom), the generated functions and the five testing requirements match the code.
**Implementing code:** `crates/sfmtool-core/src/camera/intrinsics/registry.rs` (`camera_models!` :76–195, invocation :197–261); `camera/intrinsics.rs:39–175`; `crates/sfmtool-sfmr-format/src/types.rs:85`; `crates/sfmtool-py/src/geometry/camera_intrinsics.rs:92–153`; `src/sfmtool/camera/cameras.py:21–152`.
**Inconsistencies:**
  - Lines 70–72 and `registry.rs:46–48` point at sfmr-file-format.md "§3" for the authoritative model table; §3 is now "Write Record" and the table is in §4 "Cameras" (`sfmr-file-format.md:674–756`). Cite the heading.
  - Lines 118–123 ("the name appears twice as an identifier … cannot drift apart") vs `src/sfmtool/camera/cameras.py:21–152`: a hand-written Python table of parameter names and order (`_CAMERA_PARAM_NAMES`, `_NATIVE_CAMERA_PARAM_NAMES`) is read by `camera/config.py:66–76`, `camera/setup.py:109,196`, `camrig/create.py:164,235`, `analyze/summary.py:738`, `compare/_core.py:417`. All 12 entries agree with the registry today; no test compares them, and the binding exposes no ordered name list (`camera_intrinsics.rs:147` returns `BTreeMap` order).
  - Lines 101–116 omit the generated `fixed_arity_model_by_name` (`registry.rs:167–174`, used at `refit_intrinsics.rs:123,222`).
  - Lines 22–24, 163–164: the `SfmrCamera` diagram has four fields; the type also has `per_image_adjustments` and `rolling_shutter_scanlines` (`types.rs:85–112`), which the conversions write empty or drop (`registry.rs:508,558–559`), so "round-trips to an equal value" holds only for a camera with no rolling shutter. Add a sentence.
  - Lines 183–187 name only the `SFMTOOL_FISHEYE` export refusal; `SFMTOOL_PINHOLE` is refused the same way (`crates/sfmtool-colmap/src/colmap_io/tests.rs:887–965`).
**Third copies:** `registry.rs:7–48` (42 lines) restates the spec's "The two types", "Why they are not merged" and "The naming invariant", and has gone stale ("the one `custom` model" at :43; there are two, :257–260). Shrink it to the contract plus the link.
**Opening:** Passes.
**Shape / prose:** Failure 5 at 121–123 and 136–138 ("The old arrangement wrote each key …", "Before the registry, the two directions were independent 100+ line matches …") → "The last row is the reason the registry exists: two hand-written matches can disagree about a key, and a camera would then write but not read back, with no build or test failure." Failure 7 at 127, "The registry is not a convention; each of these is a build failure" → "Each of these mistakes fails the build."
**Checked:** Defaults 0. Non-goals/deferrals 1 (0 stale). Model rows 15, Python table entries 12, generated items 6, testing bullets 5.
**Recommendation:** update code — STANDARDS § "Logic lives in Rust, not in Python wrappers": expose the registry's ordered `parameter_names` through the binding and derive the Python table from it; cut the `registry.rs` module doc. Update spec for the section reference and the three omissions.
> _Status (2026-12-09): **Partially done** — the `registry.rs` module doc is cut to the contract (one table, both conversions generated from it, field identifiers as keys, the two `custom` models by name) and links this spec and `sfmr-file-format.md` § "4. Cameras" in place of "§3", so its stale "the one `custom` model" is gone, branch `fix-1208-16-wrong-doc-comments`; the Python parameter-name table, the spec's "§3" reference and its three omissions, the two prose rewrites, the spec's "COLMAP's" parameter names and the tests' import of `_CAMERA_PARAM_NAMES` are open._
**Unclear / incorrect / suspicious:** Line 36–37 says "the parameter names are COLMAP's"; COLMAP's are the short ones (`f`, `cx`, `k1`). Tests import the private `_CAMERA_PARAM_NAMES` from outside `src/sfmtool/` (AGENTS.md, leading-underscore rule).

### specs/cli/other/version-command.md
**Summary:** The version line, the two `git describe` sources, the 13-line machine report, the SIMD, GPU and CUDA tables and the JSON form. Every output line, label, timeout, JSON key and key order agrees with the code.
**Implementing code:** `src/sfmtool/cli.py:268–308`; `_version.py`; `_machine_report.py`; `crates/sfmtool-core/src/machine.rs`; `crates/sfmtool-py/src/lib.rs:200–289`; `crates/sfmtool-py/build.rs`; `tests/test_version_command.py`.
**Inconsistencies:**
  - Lines 188–191 (and the same text at `machine.rs:22–27`) put "the patch kernels" wholly in the AVX2+FMA tier; the keypoint localizer's wide-span path dispatches on AVX2 alone (`crates/sfmtool-core/src/patch/keypoint_localize/kernels.rs:101`). Add it to the AVX2-only list in both.
  - Line 228 ("The request panicked") vs `machine.rs:354–356`: `failed` is also returned when the probe thread cannot be spawned. Line 167: the CPU line also prints `cores unknown` (`_machine_report.py:262`).
  - `crates/sfmtool-py/src/lib.rs:25–27,334–335` say `sfm version` reads `_build_git_describe` "in `sfmtool/cli.py`"; it is read in `_version.py:85`. Code comments wrong.
**Third copies:** `crates/sfmtool-py/build.rs:4–31` (28 lines) restates spec 119–148 nearly sentence for sentence; `machine.rs:20–27` (8 lines) duplicates spec 185–192, with the same omission. Shrink both to the contract plus the link.
**Opening:** Passes.
**Shape / prose:** no findings. A departure that works: one literal output block, then one table row per output line (label, JSON key, meaning, source). A candidate shape in `specs/TEMPLATE.md` for commands whose product is a report.
**Checked:** Defaults 7 (0 wrong). Non-goals/deferrals 0. Output lines 14, JSON keys 13 (0 wrong).
**Recommendation:** update spec — three small additions; correct two code comments.
> _Status (2026-12-09): **Partially done** — the two `crates/sfmtool-py/src/lib.rs` comments (crate doc and the `_build_git_describe` registration) now name `sfmtool/_version.py`, branch `fix-1208-16-wrong-doc-comments`; the three spec additions and the `build.rs` and `machine.rs` copies are open._
**Unclear / incorrect / suspicious:** none.

### specs/core/camera/mipmaps.md
**Summary:** The mip level files of an out-of-core photograph: which photographs have them, names, the APP15 record, the `mipmap_options` workspace object, the build, the currency tests and rectangle decodes. Every signature, constant, error variant, record field and level-table row checked agrees. The differences are in the wording of the currency tests, one edge case in the code and one future-tense sentence. `ws-mipmaps-command.md` was read beside it.
**Implementing code:** `crates/sfmtool-core/src/camera/mipmap.rs` and `mipmap/{layout,location,build,file,record,region,tile,check,prune}.rs`; `crates/sfmtool-core/src/workspace/mipmap_options.rs`; `crates/sfmtool-py/src/{workspace.rs:695–724,photographs.rs:546–665}`; `src/sfmtool/_commands/ws.py:190–365`.
**Inconsistencies:**
  - The rule for when the original is hashed is stated three ways. `mipmaps.md` 459–462: the time does not match, or the `source` differs only in case. `ws-mipmaps-command.md` 84–85 and the doc comment at `mipmap/check.rs:56–57`: only the time. `mipmap/record.rs:206–235`: both, and also when the record's `source_modified_ns` is `null`. Code right; make the two specs and the doc comment state it.
  - Lines 449–454 ("stale naming the first that fails", with scan wholeness inside test 1) vs `mipmap/file.rs:170–228`: the scan is checked last, after the `source`, level size and original size. Move the clause or drop the claim of exact order.
  - Line 466 (test 5: `stored_levels` "equal the other files'") vs `mipmap/build.rs:104–111`: each is compared with the layout's `K`. Line 416–419 ("that the hash finds is another original's") vs `build.rs:358–361`: the warning fires on any failed check of a case-only record.
  - Line 166–167, "the photograph cache is to call it in a path's slot": it does (`photograph_cache/build.rs:383`). Stale future tense.
  - Line 3–4 "about a gigabyte to hold" vs line 632 (571.5 MiB as RGB); 919–922 MiB is the peak of a build.
  - `ws-mipmaps-command.md` 274–279 (build, check and prune "each with a `Progress`") vs `ws.py:311`: the check's dry-run prune is called without `progress`.
**Third copies:** `mipmap/tile.rs:335–355,515–523` (30 lines) re-derive spec 538–582 (margins, per-component threads, the 200 ms figure) without linking it; `build.rs:171–203` (33 lines) restates spec 393–435, and `build.rs:326–329` repeats the write-order reason again. Shrink the code copies.
**Opening:** Passes.
**Shape / prose:** Failure 7, mild: line 4–5 "should not pay that each time" → "should not incur that cost on every read"; line 566 "those threads wait their turn to run" → "those threads wait for a free core". A departure that works: a "Measurements" section apart from the design sections, stating machine and library versions.
**Checked:** Defaults 9 (0 wrong). Level-table rows 4, record fields 18, region rules 7 (0 wrong). Non-goals/deferrals 1 (1 stale: line 166–167).
**Recommendation:** update spec for the currency-test wording and the stale sentence; update code for the two items below and `ws.py:311` (STANDARDS § "Long-running functions take a Progress").
**Unclear / incorrect / suspicious:** *Unconfirmed by running:* `mipmap/check.rs:124` probes for `location.level_path(layout.stored_levels(), options.jpeg_quality)`. For an out-of-core photograph 1 px high or wide, `K` is 0 (`layout.rs:198–204`), so the probe is the `-mip0` name at `jpeg_quality`, though `-mip0` is written at `full_resolution_jpeg_quality` and a region-readable original has no file at all; `sfm ws mipmaps --check` would report it missing after every build. No test covers `K = 0`. Separately, line 337–340 says a mip level file "is not a file format in the sense of the I/O-shape standard": STANDARDS § "Every file format has the same I/O shape" does not name cache files as out of scope, and `format-versions.md` does not mention the record, which carries `version: 1`. Either the standard names it or the sentence is a documented exception.
### specs/core/bench/fill-surface-gaps.md
**Summary:** `bench::fill_surface_gaps` (new in #1549): the site search between neighbouring patches, the measurement of each fill-in with the bench steps, the acceptance tests, the report and the binding. Every struct, field, variant, signature, default, test order and constant compared agrees. The new code passes the three standards checked: one function taking `&Progress` with cancel checks inside both parallel loops (`fill_surface_gaps.rs:795–857`, `sites.rs:603–617`); points at infinity skipped and counted (`sites.rs:177–180`); caller input refused by `check_preconditions`, `validate_patch_surface` and `check`.
**Implementing code:** `crates/sfmtool-core/src/bench/fill_surface_gaps.rs` and `fill_surface_gaps/{sites,agreement,tests}.rs`; `crates/sfmtool-core/src/bench/tests/fill_surface_gaps.rs`; `crates/sfmtool-py/src/bench/fill_surface_gaps.rs`.
**Inconsistencies:**
  - Lines 159–161 ("A capture of a few thousand points has a hundred times as many candidate pairs as sites") vs `fill-surface-gaps-measurements.md` 73–79, 128–131: the two runs have 3,594 pairs for 992 sites (3.6×) and 13,905 for 244 (57×). Replace the figure with the measured ratios.
  - Lines 585–591 (`check` refuses a `max_size_ratio` "under 1" and a `max_slope_difference` "that is negative or not a number") vs `fill_surface_gaps.rs:177,197`: both also refuse `+inf` (`is_finite()`), so `inf` cannot turn the crease test off; the test uses `1e6`. Code right; say "not finite".
  - Lines 377–378 and 411–413 vs `fill_surface_gaps.rs:1107–1136`: the geometry search starts from the first `in` observation with a pixel when the reference was turned `out`, is skipped when there is none, and every `GeometrySearchError` but `Cancelled` and `Photograph` is ignored (`Err(_) => {}`, :1134), so "a bench step that refuses the track drops the fill-in as `Step`" does not hold for this step. Deliberate in the code; add a sentence.
  - The interface block (35–148) omits `SiteRefusals::total`, `FillInDrop::NAMES` and `FillInDrop::name` (`fill_surface_gaps.rs:267,384,395`), which the prose at 162 and 626 uses. Lines 404–409 omit that a site with fewer than two seeds drops as `TooFewViews` before any step (`:1012–1018`).
**Third copies:** `fill_surface_gaps.rs:695–754` (60 lines) restates §§ Sites, Measurement, Acceptance, A second run and Determinism; `:70–77` re-derives why the residual is not the noise (spec 311–317). Shrink both to the contract plus the link.
**Opening:** Passes.
**Shape / prose:** Failure 7, mild, line 560: "so the width costs nothing that matters" → "so computing in `f64` adds no measurable time".
**Checked:** Defaults 24 (13 table rows, 11 binding keywords; 0 wrong), 7 constants (0 wrong). Non-goals/deferrals 6 (0 stale).
**Recommendation:** update spec — the code is right in each difference.
**Unclear / incorrect / suspicious:** The example at line 193 sorts with `partial_cmp(...).unwrap()`, which panics on a NaN `z`; the viewer uses `total_cmp` (`crates/sfm-explorer/src/state/edits/fill_surface_gaps.rs:144–152`). The draft `drafts/fill-surface-gaps-amendment.md` links and is linked, and nothing it proposes for core is built; the non-goal "It does not derive the keypoint noise" (706–707) has no link to the draft item that proposes it.

### specs/core/bench/fill-surface-gaps-measurements.md
**Summary:** The keypoint-noise measurement on four ground truths and a first and second run on the dino ground truth. Its tables are internally consistent (ten sums and ratios recomputed), and every figure the design spec cites from it agrees except "a hundred times" above.
**Implementing code:** no script or example is named; the bindings and `sfm xform` options it names exist (`_arg_parser.py:775,799,863`).
**Inconsistencies:** none.
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** no findings.
**Checked:** Defaults 1 (0 wrong). Non-goals/deferrals 1 (0 stale).
**Recommendation:** update spec (optional) — name the script or call that reproduces each table; the measurement cannot be re-run from the repository as written.
**Unclear / incorrect / suspicious:** The refusal table omits `too_few_edge_texels`; the sums show it was 0.

### specs/cli/reconstruction/xform/find-points-at-infinity.md
**Summary:** `sfm xform --find-points-at-infinity`: clustering untracked keypoint directions, descriptor confirmation, the point-or-bearing decision, and appending `w = 0` points, with calibration tables. The interface block, defaults, summary fields, error mapping and printed lines match. The Algorithm and Reuse map sections describe an earlier Python design.
**Implementing code:** `crates/sfmtool-core/src/analysis/infinity/discover.rs` (`InfinityParams`, `find_infinity_tracks`, `SfmrReconstruction::find_points_at_infinity`); `crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs:2183–2228`; `src/sfmtool/xform/_find_points_at_infinity.py`; `xform/_arg_parser.py:687–715`.
**Inconsistencies:**
  - Lines 188–189 vs `discover.rs:131–137`: the public `find_infinity_tracks` runs `assert_eq!` on the lengths of `descriptors`, `image_index` and `feature_index`. Code wrong (not reachable from Python: `discover.rs:537–601` builds the slices at equal length).
  - Lines 207–209 vs `discover.rs:494–502`: `find_points_at_infinity` reads every image's `.sift` file and takes no `&Progress`; the binding has no `progress`. Known: `reports/2026-11-13-hygiene-audit.md:422`.
  - Lines 126–136, 168, 445–452: step 1 is said to use `get_sift_path_for_image` + `SiftFile`, `pixel_to_ray_batch` and `KdTree3d`, to "cap `k` per query", to run steps 2–6 in core, and to emit through `clone_with_changes`. The code runs all seven steps in Rust with `read_sift_partial`, per-keypoint `pixel_to_ray`, `PointCloud3`, an uncapped `within_radius` (`discover.rs:148`) and `clone_for_edit` + `rebuild_derived_fields` (`:551–577,665–772`). Spec stale.
  - Lines 139–140 "(and ideally a Lowe ratio test …)": the ratio test always runs (`discover.rs:204–209`). Lines 238–240 do not state the refusals `eps_deg <= 0` and `min_views < 2` (`_find_points_at_infinity.py:39–42`).
**Third copies:** `discover.rs:13–19` (7 lines) restates § "The geometric insight" after linking the spec; shrink.
**Opening:** Passes.
**Shape / prose:** Failure 5: the "Reuse map" (440–453) is a build plan; the heading at 65 ("The `sfmtool-core` crate already implements un-projection"); 240–243 and 364–368 ("Before, discovery decided on the inverse-depth z rule…") narrate a change and name `inverse_depth_z`, which no longer exists. Failure 7: 31–32 "the way distant stars anchor a sextant" (delete); 85 "physical knob", 343 "`ε` is a distance dial" → "`ε` sets the distance cutoff"; 276 "The strawman." → "The baseline for comparison."; 285–286 "a pure-noise tell" → "which shows the track is noise"; 321–323 "swallowing dozens of real tracks … collapses to a sane ≤16 images" → "merging dozens of real tracks … splits into tracks of at most 16 images"; 326 "sweet spot" → "work best".
**Checked:** Defaults 6 (0 wrong). Non-goals/deferrals 4 (2 stale: "Cap `k`", "ideally a Lowe ratio"). Interface items 9, printed lines 6 (0 wrong).
**Recommendation:** update code — STANDARDS § "Caller input never panics" (`find_infinity_tracks`) and § "Long-running functions take a Progress"; update spec for §§ Algorithm and Reuse map and the residue.
> _Status (2026-12-09): **Partially done** — `find_infinity_tracks` returns `InfinityInputError` for a slice not as long as `dirs` and for an `eps_deg` that is not finite or not in `(0, 180]`, a `desc_thresh` or `ratio` that is not finite and positive, or a `min_views` under 2; `find_points_at_infinity` checks the same parameters before it reads anything (`PointOrBearingError::Discovery`), takes a `&Progress` (phases `reading keypoints`, with a count of `images`, `clustering directions` and `deciding tracks`, a cancellation check before each image), and its binding takes `progress=None` and raises `ValueError` and `InterruptedError`; the Python transform's `eps_deg` and `min_views` checks are gone, so `--find-points-at-infinity nan` and `0` print the core's reason after `--find-points-at-infinity: `, and the step prints its phases. The spec's Algorithm describes the Rust steps, the Reuse map is gone, the refusals and the progress are stated, the change narration and `inverse_depth_z` are gone, the Failure 7 phrases are replaced, `discover.rs`'s copy of § "The geometric insight" is gone, and `batch-triangulation-api.md` lists `left_unusable`. Open: renaming `InfinityParams` to `*Options`, left for the rename batch, branch `fix-1208-08-find-infinity-tracks-input`._
**Unclear / incorrect / suspicious:** `InfinityParams` is a settings struct (`*Options` rule). Only the Python transform checks `eps_deg` and `min_views`; the core function and binding accept a NaN or non-positive `eps_deg`, and `--find-points-at-infinity nan` passes the `<= 0` check. `batch-triangulation-api.md:942–944` lists the classify summary keys without `left_unusable`, which the binding sets (`sfmr_reconstruction.rs:1774`).

### specs/cli/reconstruction/xform/select-points-command.md
**Summary:** `sfm xform --select-points COUNT[,key=value…]`: the keys, refusals, printed lines and the relation to `--include-by-distribution`. Key names, least values, messages, printed lines, the 5% test and the two-observation minimum match. One refusal a user will meet is not stated.
**Implementing code:** `src/sfmtool/xform/_select_points.py`; `xform/_arg_parser.py:572–614`; `crates/sfmtool-py/src/reconstruction/point_subset.rs:311–391`; `crates/sfmtool-core/src/reconstruction/point_subset.rs` (`PointSubsetOptions`, `DEFAULT_MIN_OBSERVATIONS_PER_IMAGE`, `validate`).
**Inconsistencies:**
  - Lines 23, 44 (`per_image` at least 1, no other condition) vs `_select_points.py:47–49` and core `point_subset.rs:832–838`: with `min_per_image` not given, the default floor of 20 applies, so `--select-points 5000,per_image=10` fails at run time with "the minimum of 20 observations per image is above the cap of 10". The spec shows this error only for an explicit `min_per_image=30` (70–76). Either state it or have the step lower the default floor to the cap.
  - Lines 22, 96: when `min_per_image` is given the header also prints ", at least M per image" (`_select_points.py:90–93`); not shown.
**Third copies:** `_select_points.py:15–21` (7 lines) holds the measurement behind the 5% warning share; the part that justifies 5% ("0.496 to 0.512 at 6 to 8 percent") is in no spec. Move it to the spec and shrink the comment.
**Opening:** Passes.
**Shape / prose:** no findings. A departure that works for a CLI spec over a core operation: syntax → refusals → code pointer ("it chooses nothing itself") → output examples → relation to the sibling option.
**Checked:** Defaults 7 (0 wrong). Non-goals/deferrals 1 (0 stale). Testing items 5 (all exist).
**Recommendation:** discuss — lower the default floor to the cap in the step, or state the interaction in the spec.
> _Status (2026-12-09): **Done** — the floor a caller does not give is now `sfmtool_core::reconstruction::point_subset::default_min_observations_per_image(cap)`, 20 or the per-image cap where that is lower, which the selection bindings (`select_point_subset`, `select_point_subset_of_tracks`, `bundle_adjust_point_subset` and `bundle_adjust_point_subset_at_focals`) take when `min_observations_per_image` is `None`, now their default; so `--select-points 5000,per_image=10` tops images up to 10, and a `min_per_image` given above `per_image` is still refused. Both specs state the rule, the command spec shows the `, at least M per image` header part, and the measurement behind the 5% warning share moved from `_select_points.py` into the command spec's § "Output". New tests: `test_a_cap_alone_below_the_default_floor_lowers_the_floor`, `test_with_no_floor_given_a_cap_below_20_is_the_floor`, and the function's doc example. The step still passes no `progress`: the selection took 0.12 s on 2 million points with 10 million rows, and `filter_observations_by_mask` reports phases but no count, so the `_poll_count` echo the other xform steps use would print nothing, and a call given no `Progress` already runs Python's signal handlers at each phase, as one given a `Progress` with no handler does; branch `fix-1208-11-small-spec-facts`._
**Unclear / incorrect / suspicious:** `SelectPointsFilter.apply` passes no `progress` to `select_point_subset` or `filter_observations_by_mask`, though both bindings take one.

### specs/core/bench/patch-file.md
**Summary:** Saving a point or bench track to a `.sfmr-patch.json` file and loading one as an editable track with a match report. Six signatures, two structs, 13 error variants and the tolerances match. Drift: one overstated bound, three load warnings the spec omits, and change-history wording.
**Implementing code:** `crates/sfmtool-core/src/bench/patch_file.rs`; `crates/sfmtool-py/src/bench/patch_file.rs`; `crates/sfm-explorer/src/save_patch.rs`, `app/save.rs:150–200`.
**Inconsistencies:**
  - Lines 147–150 ("interpolated on a coarse grid, within `0.02` px of the exact projection") vs `crates/sfmtool-core/src/camera/distortion/ray_grid.rs:25–29,285–297`: the 0.02 px test runs only at each cell's centre and edge midpoints, and `distortion/tests.rs:1761–1768` asserts only `< 2 × tol` in the interior. The spec states a bound the code does not guarantee at every texel (see the format spec below).
  - Lines 232–243 vs `patch_file.rs:826–838,860–869,920–930`: the load also warns for target images with no pose, a patch centre that does not project into a posed image, and a file bitmap left off. Lines 213–216 omit that the reference is none when the target has no reference-observations column (`:990–996`).
  - Lines 30–32 ("The module is bound as `sfmtool.bench`"): four functions are bound; `patch_file_data` and `track_from_patch` are not (`sfmtool-py/src/bench/patch_file.rs:286–291`).
**Third copies:** `patch_file.rs:7–23,58–63,295–302,595–602` and the binding's `:160–165` (about 45 lines) restate spec 95–101 and 245–262. Shrink to value or contract plus the link.
**Opening:** Passes.
**Shape / prose:** Failure 5: 17–21 "The format itself stays in … and its I/O stays in" → "is implemented in … is in"; 198–200 "keeps the per-image rule it has always had" → "writes visibility per image"; 293–295 "the same RMS the old load-to-point path wrote" → "the RMS measured against the target's cameras"; 224–225 cites a private test helper. The `PatchFileRows` / `apply_on_commit` explanation appears three times (103–110, 195–200, 295–301).
**Checked:** Defaults 8 (0 wrong). Non-goals/deferrals 2 (0 stale).
**Recommendation:** update spec.

> _Status (2026-12-09): **Partially done** — the spec names the four bound functions, lists every load warning (eight, among them unposed images, a patch centre that projects into no posed image and a bitmap left off), says the reference is none without a reference-observations column, explains `PatchFileRows` / `apply_on_commit` once in Implementation notes and refers to it, drops the test-helper sentence and the change-history wording; `bench/patch_file.rs` and the binding's `save_point_patch` comments shrink to the contract and a spec reference, branch `fix-1208-13-sfmr-patch-spec`. Still open: the `0.02` px sentence (lines 147–150) waits on the decision recorded under `sfmr-patch-file-format.md` below._

**Unclear / incorrect / suspicious:** none.

### specs/formats/sfmr-patch-file-format.md
**Summary:** The `.sfmr-patch.json` format, version 1: one point, its patch frame, surface, bitmap and per-observation grids as readable JSON. It stands alone (failure 6: no finding) and matches the crate on keys, types, null handling, key order and nearly every validity rule. Its I/O has the standard four functions in `sfmtool.fileio` (`crates/sfmtool-py/src/fileio/sfmr_patch.rs:274–305`).
**Implementing code:** `crates/sfmtool-sfmr-patch-format/src/{json,types,read,write,verify}.rs`; `crates/sfmtool-sfmr-format/src/patch_surface.rs:787–969`; `crates/sfmtool-archive-io/src/image_name.rs:57–89`.
**Inconsistencies:**
  - Line 192 (`image_name`: "not empty, not absolute, with no `.` or `..` component, no `\` and no control character") vs `image_name.rs:74–86`: the reader also refuses an empty component (a doubled or trailing `/`) and a name starting with an ASCII letter then `:`. A second tool following the spec can write a file this reader refuses. State both rules.
  - Lines 208–210 ("a writer may interpolate the projection of the flat square, within `0.02` pixels of the exact one") vs `ray_grid.rs:25–29,285–297` and `distortion/tests.rs:1761–1768`: this library's writer tests 0.02 px at probe points only and its own test allows up to 0.04 px elsewhere. A conformance number that the reference writer can exceed. Restate the bound or tighten the code.
  - Line 96 ("refuses a larger one before it reads any grid") vs `json.rs:95,129`: the text is deserialized whole first; the check runs before any `R × R` array is allocated → "before it allocates any grid". Lines 216–220: `half_extent` (a 64-bit float, `json.rs:405`) is in neither precision list. Lines 35–37: a `version` that is not an unsigned integer is a JSON-shape error, not "unsupported version" (`json.rs:85–93`).
**Third copies:** `types.rs:68–72` holds the reason the stated normal and half-extent are checked, which spec 125–126 lacks; move it into the spec.
**Opening:** Passes.
**Shape / prose:** Failure 7, line 96: "so a small file cannot ask it for an enormous one" → "so a small file cannot make a reader allocate a large grid". Failure 5, lines 339–340 ("The format's version does not change with that ownership"): delete. A departure that works: § "What a conforming file is" gathers every validity rule and the consumer's matching rule in one place; a useful optional section for TEMPLATE.md's format guidance.
**Checked:** Defaults 9 (0 wrong). Keys 28, surface rules 4 (0 wrong). Non-goals/deferrals 0.
**Recommendation:** update spec for the image-name rules and the three small items; discuss the 0.02 px tolerance.

> _Status (2026-12-09): **Partially done** — `image_name` now refers to the `.sfmr` format's image-name rule, which states both refusals, rather than restating part of it; "allocates any grid" and the plain wording at line 96; `half_extent` is in the 64-bit list; a non-integer `version` is a JSON-shape error; the reason the stated normal and half-extent are checked moved from `types.rs` into the spec; the ownership sentence is deleted; `content_xxh128` is the `.sfmr` file's, linked to its definition. Branch `fix-1208-13-sfmr-patch-spec`._
>
> _Status (2026-12-09): **Needs decision** — the `0.02` px tolerance. The coarse grid implies no bound everywhere: a cell is accepted when its centre and four edge midpoints are within `0.02` px (`ray_grid.rs:24–29,262–299`), and those are the bilinear error's extrema only for a separable-quadratic warp, which a fisheye or equirectangular projection is not; `coarse_grid_error_within_bound` asserts `max_err < 2·COARSE_GRID_TOL_PX` (`distortion/tests.rs:1761–1768`). Choose: tighten the code so `0.02` px holds at every texel (for example, check every texel of a cell, or refine a cell until it does) at some cost to the fast path; or loosen both specs to what is tested, saying the `0.02` px bound is checked at each cell's probe points and the error elsewhere stays under `0.04` px in the test sweep. The `0.02` text in both specs is unchanged until then._

**Unclear / incorrect / suspicious:** Line 106 says the hash is "the source reconstruction file's content hash" without saying the source is a `.sfmr` file or linking that format.

### specs/gui/measurement-view.md
**Summary:** The Measurement View panel, the Scene tree's Measurements group, the bench steps on a measurement item, Auto-Commit, the drawing in the 3D view and Image Detail, and the MCP tools. 27 numbers, about 30 label strings and 23 tool names match the code. The drift is in sentences about the 3D view's point menu that still describe the old G3, in the interface block, and in § "Artificial measurements".
**Implementing code:** `crates/sfm-explorer/src/{measurement_view.rs,measurements.rs,measurement_marks.rs,bench/measurement.rs,scene_graph/measurements.rs,viewer_3d/mod.rs,viewer_3d/measurements.rs,dock.rs,mcp/measurements.rs}`; `state.rs` (`click_measurement`, `click_endpoint`); `state/edits.rs` (`apply_point_gesture`).
**Inconsistencies:**
  - Lines 886–888 ("a right-click on a point, which selects it (G3) and keeps the item focused"), 900–904 and the Testing sentences at 1587–1588, 1593 vs `viewer_3d/mod.rs:698,742–768` ("Opening the menu selects nothing") and the test at `viewer_3d/tests.rs:328–348`, which asserts the selection is unchanged. The point is selected only when an entry is chosen (`state/edits.rs:1044`). Code right under the current G3. `reports/2026-11-21-gui-interaction-audit.md:248–262` marks the spec side Done; it holds at 443, 627 and 772 but not here.
  - Lines 1404–1409 ("No checked-in reconstruction has measurements … The first real ones will be `dino_dog_toy`'s four") vs `test-data/images/seattle_backyard/seattle_backyard_ground_truth_v01.sfmr`, which holds a `measurements/distance/` section with three rows (#1433).
  - Lines 173–175: `texel_under_ray(patch_frame, origin, direction, surfel_scale)`; the function takes a fifth argument, `surface: Option<&PatchSurfaceHeights>` (`measurements.rs:778–784`).
  - Lines 239–244, 272–277, 289–298: `MeasurementGesture::Select(DrawnId)` and `SelectEndpoint` "applied as `state.select_endpoint(...)`"; both variants carry a `Click` (`measurement_marks.rs:910–913`) and are applied through `click_measurement`, `click_endpoint` and `click_item_endpoint` (`dock.rs:1102–1108,1246–1256`; `state.rs:1931–1957`), the G1 code path, which the interface block does not list.
**Third copies:** `measurement_view.rs:4–37` (34 lines) restates the layout and every endpoint gesture; `viewer_3d/measurements.rs:30–40` (11 lines) repeats the 45-degree reason for `PULL_POINTS` (spec 1257–1263). Shrink both.
**Opening:** Passes.
**Shape / prose:** Failure 4: lines 1217–1278 are one 60-line paragraph transcribing the 3D pass; the Testing section (1448–1743, about 300 lines) lists test contents sentence by sentence and is where two of the stale sentences sit. Failure 5: 1056 "so `History` needs nothing new" (delete); 1104 "Undo, Discard and Delete stay as they were" → "do not depend on Auto-Commit". Failure 7: 1027 "a click that says nothing new" → "a click that adds no information"; 653 "naming the ways in" → "naming the gestures that put a measurement on the bench". Rules restated: 616–618 (G5), 619–621 (G2), 1292–1294 (G6); cite the number. A departure that works: the per-step "Label in the Edit History" tables.
**Checked:** Defaults and numbers 27 (0 wrong). Non-goals/deferrals 7 (1 stale). Gesture sentences 16 (2 stale against G3).
**Recommendation:** update spec — the code follows G1 to G3.
> _Status (2026-12-09): **Done** — `measurement-view.md` says the 3D view's point menu opens with nothing selected and that choosing an entry selects the point (`AppState::apply_point_gesture`), so only that menu meets a point of another node, and its Testing list says the same; § "Artificial measurements" names the three distances in `seattle_backyard_ground_truth_v01.sfmr` and says the dino ground truth has none; the interface block gives `texel_under_ray` its `surface` argument, `MeasurementGesture` its `Click`, and lists `click_measurement`, `click_endpoint` and `click_item_endpoint`, which the gesture examples now call; the 3D drawing paragraph is split into short paragraphs and a list, and the occluder fact moved into it from the `PULL_POINTS` comment, which with `measurement_view.rs`'s module doc is cut to its contract and a pointer to the spec; the G2, G5 and G6 restatements cite the rule, and the four prose items are fixed. `viewport-navigation.md:85` and 152–154 no longer say the right-click selects the point. Branch `fix-1208-10-measurement-view-spec`._
**Unclear / incorrect / suspicious:** `specs/gui/viewport-navigation.md:85` ("selects that point and opens a small menu") and 152–154 carry the same stale G3 text.

### specs/gui/track-table.md
**Summary:** The Track Table panel: columns, sort and bounds, the Crop and Patch picture columns, the reference-pick task, the stale-rows rule, the 3D filter, the wire query and the table job. 20 constants, 15 gesture sentences and the MCP names and arguments match; one fact is wrong.
**Implementing code:** `crates/sfm-explorer/src/track_table_panel.rs` and `track_table_panel/{filter,pictures,wire,job,picks}.rs`; `mcp/track_table_query.rs`; `layout.rs:190–205` (`Tab::ALL`); `state.rs:1920` (`click_point`).
**Inconsistencies:**
  - Lines 49–50 ("the tenth panel") and 950 ("the tenth tab") vs `layout.rs:190–205` and the test `the_panel_is_the_eleventh_tab_titled_track_table` (`track_table_panel/tests.rs:126–129`); the spec's own 1200–1201 says "among the eleven". `dock.rs:6` ("Names the ten panels") is stale too.
  - Lines 706–710 ("Clicking a row … calls `AppState::select_point`") vs `track_table_panel.rs:1051–1052`: the row calls `click_point` (`state.rs:1920–1926`), which deselects on a Ctrl-click of the selected row. Name it and the Ctrl-click, which the Testing list omits though a test covers it (`tests.rs:1130`).
  - G3 / G8, spec silent: a row reads `clicked()`, `double_clicked()` and `hovered()` only (`track_table_panel.rs:1875–1943`), so a point has a context menu in the 3D view (`viewer_3d/mod.rs:868`) and on an Image Detail feature (`image_detail/overlay.rs:493`) and none on its table row. Not in the 2026-11-21 interaction audit. Needs a decision: open the point menu on the row, or say a right-click on a row does nothing.
**Third copies:** `track_table_panel.rs:2296–2309` (14 lines) restates § "The reference photograph"; shrink.
**Opening:** Passes.
**Shape / prose:** Failure 7: line 22 "The panel is the viewer's face of the **track table**" → "The panel shows the **track table**"; 872 "a table nobody ticks them in never pays for them" → "they are not computed for a table in which none is ticked". Failure 5: 59–60 "showing the same panels as it did before the table existed". A departure that works: a Testing section with one sentence per test, grouped by test file.
**Checked:** Defaults 20 (0 wrong). Non-goals/deferrals 13 (0 stale). Gesture sentences 15. The draft `drafts/track-table-remove-matching-points.md` is not built and the two link each other.
**Recommendation:** update spec ("eleventh", `click_point`); discuss the row menu.
> _Status (2026-12-09): **Partially done** — the spec calls the panel the eleventh in § "Placement" and § "Testing", and `dock.rs` names the eleven panels with Measurement View; § "Selection and hover" says a row's click calls `AppState::click_point` and a Ctrl-click on the selected point's row deselects it, which the Testing list now names; `rule_found_no_reference`'s doc comment is cut to its contract and a link to § "The reference photograph", which already held each of its facts; the three prose items are fixed. The row menu is open, **Needs decision** — open the point context menu on a right-click of a Track Table row, as the 3D view and an Image Detail feature do, or state that a right-click on a row does nothing; the spec stays silent on it until then; branch `fix-1208-11-small-spec-facts`._
**Unclear / incorrect / suspicious:** none.
### specs/gui/interaction-rules.md
**Summary:** The rules G1 to G13 for every pointer gesture in the viewer, with a section naming the functions that carry them. G3 as changed by #1515 (a right-click selects nothing) matches the code at every menu site: all 14 go through `context_menu::{on_secondary_click, on_secondary_click_where, once_decided}`, and the three places that read `clicked_by(Secondary)` themselves only record the menu's target (`image_browser.rs:898`, `image_detail/overlay.rs:488`, `viewer_3d/mod.rs:710–734`). G4 and G5 were spot-checked and match (`viewer_3d/mod.rs:61,66,1655`; `image_detail/mod.rs:149`, `view.rs:219–235`).
**Implementing code:** `crates/sfm-explorer/src/context_menu.rs`; `viewer_3d/{mod,input}.rs`; `image_detail/{overlay,input}.rs`; `image_browser.rs`; `scene_graph/`; `track_view/body/table.rs`; `state.rs:1886–1943` (`click_*`).
**Inconsistencies:**
  - G3 (lines 92–108) vs `viewer_3d/input.rs:410–413,429,454–466` and `image_detail/input.rs:83–98`, *read from the code, not reproduced*: both panels act on `pointer.is_moving() && pointer.any_down() && hovered()`, with no drag threshold. A right press that moves less than egui's click threshold zooms the 3D camera and calls `leave_camera_view()` (Image Detail: `zoom_at`), and egui still counts it as a secondary click, so the menu opens as well. The rule is right; the code would change.
  - `image_browser.rs:510–529` starts the minibar scrub on `drag_started()` / `dragged()`, which egui sets for any button, so a right-button drag on the minibar changes the selected image; `:686–688` is commented "Left-button drag" and pans on any button. `multi-panel-image-browser.md:421` says only that a right click on the minibar opens no menu.
  - `specs/STANDARDS.md:455–456`, "what a right-click selects and how its menu opens (G3)", reads as the old rule → "that a right-click selects nothing and how its menu opens (G3)". `measurement-view.md:886–887` is the one sentence in `specs/gui/` that still states the old G3 (see that section).
  - Rules restated beside their citation: 13 sentences repeat G3 as "(G3, which selects nothing)" or "selects nothing (G3)" (`measurement-view.md:443,627,772`; `multi-panel-image-browser.md:420,1395`; `scene-graph.md:684,811`; `track-view.md:2464,2567`; `viewer-3d-bench-layer.md:706`; `viewport-navigation.md:99,252`; `edits/retriangulate-point.md:58`), and four restate G4 (`scene-graph.md:770,892`; `track-table.md:715`; `viewport-navigation.md:216`). #1515 had to edit each G3 copy by hand and missed one. Cut them to the bare citation.
  - Citations: 130 `G<n>` citations in `specs/gui/` outside this file, all naming a rule that exists; 54 read against the rule text, 1 wrong (`measurement-view.md:887`).
**Third copies:** `scene-graph.md:987–997` explains why a long left press reads as a secondary click on Windows, as `context_menu.rs:4–30` does. The module doc is the right home; shrink the spec paragraph to a link.
**Opening:** Passes.
**Shape / prose:** Lines 8–13 list the gestures twice in one sentence; cut the second list ("…so that each means the same kind of thing in every panel").
**Checked:** Defaults 3 (0 wrong). Non-goals/deferrals 1 (0 stale). Rules read against code: G3 in full, G4, G5.
**Recommendation:** update spec (`STANDARDS.md:455`, the restatements); update code after a reproduction — STANDARDS § "A viewer gesture follows the interaction rules" for the right press that zooms, and decide the minibar's any-button drag.
> _Status (2026-12-09): **Partially done** — `STANDARDS.md:455–456` now reads "that a right-click selects nothing and how its menu opens (G3)", and `measurement-view.md:886–887` no longer states the old G3, branch `fix-1208-10-measurement-view-spec`; the restatements, the right press that zooms and the minibar drag are open._
>
> _Status (2026-12-09): **Partially done** — the 13 G3 and four G4 restatements are cut to the bare citation, as are three more found the same way (the two "selecting nothing" rows of `viewport-navigation.md`'s binding table, and G5's and G1's content beside the endpoint block's click in `measurement-view.md`), and, in the audit of the change, G4's beside the set framing of `camera-intrinsics.md` and `scene-graph.md` and G6's beside the endpoint block's hover; `scene-graph.md` § "Panel plumbing" keeps one sentence and a link to `context_menu.rs`'s module documentation in place of its Windows input explanation, all of whose facts are in that module's and `restore_mouse_button_from`'s doc comments, and `architecture.md` and `multi-panel-image-browser.md` point at that module documentation directly; the second gesture list in `interaction-rules.md`'s opening is cut, branch `fix-1208-14-gui-rule-restatements`. `STANDARDS.md:455` and `measurement-view.md:886–887` are on PR #1582. Still open: the right press that zooms (needs a reproduction) and the minibar's any-button drag._
**Unclear / incorrect / suspicious:** Known, from `reports/2026-11-21-gui-interaction-audit.md`: its findings 6 and 15 (G3) are Done and the code confirms both; 7 (`app.rs:1398–1410`, Alt+click also selects), 12 (`image_browser.rs:869`, a click stops the animation) and 13 (`track_view/body/table.rs:1751`, `extend = command || shift`) still hold, so that report stays open. On platforms other than Windows `secondary_down` is hard-coded `false` (`viewer_3d/input.rs:426–427`), so a right-drag takes the left-drag branch.

### specs/gui/edits/fill-surface-gaps.md
**Summary:** The Scene tree's Fill Surface Gaps entry (new in #1553): its gate, the worker job, the version and Action Log sentence, the per-session report and the two MCP tools. Menu order, the hover text, the gate's order and sentences, the 1:9 progress split, phase names, cancel points, tool names, the eleven settings and the report paging all match; every Testing bullet has a test.
**Implementing code:** `crates/sfm-explorer/src/state/edits/fill_surface_gaps.rs`; `background/mod.rs:488,1097,1229,2207–2222`; `scene_graph/menus.rs:40–60,366–399`; `mcp/fill_surface_gaps.rs`; `mcp/tools/catalog/{edit.rs:338,read.rs:612}`; `tests/ui_basic.rs:1694`.
**Inconsistencies:**
  - Lines 233–235 (a refusal "from the gate" begins `Fill surface gaps of <node> refused:`) vs `background/mod.rs:1644–1648`: with a camera model proposal open, the wire's call is refused by `start_background_task` with `PROPOSAL_OPEN_HINT` alone, with no prefix. Minor.
  - Adjacent: `edit-history.md:236–241` lists the reconstruction row's whole-reconstruction edits and omits Refit All Points and Refine All Normals, which `menus.rs:57–58` draws.
**Third copies:** Lines 65–71 quote the hover text of `menus.rs:384–391`, which no test asserts. The catalog description at `mcp/tools/catalog/edit.rs:339–377` restates the core spec's site rule with its numbers; it is the agent-facing reference, so it stays, but it is a second copy of the defaults.
**Opening:** Mild failure, shared with the other `edits/` specs: "An action on a reconstruction's row in the Scene Graph that makes the reconstruction's patches denser." does not name the viewer and uses "Scene Graph" as known. Proposed: "Fill Surface Gaps is an edit in SfM Explorer, sfmtool's desktop viewer, chosen from a reconstruction's row in the Scene tree, that adds a measured patch between each pair of neighbouring patches that look like one surface." Land in its own PR.
**Shape / prose:** The spec says "Scene Graph" (3, 53) and "Scene tree" (327); the catalog says "Scene panel". Lines 277–278 restate part of G2 ("puts its track on the bench and raises Track View") → "(G1; double-click: G2)". A departure that works for `gui/edits/`: Invocation → Mechanism → The version → Reviewing, with a numbered gate list in the code's order and an example log entry whose counts add up.
**Checked:** Defaults 12 (0 wrong). Non-goals/deferrals 8 (0 stale). Gesture sentences 3.
**Recommendation:** update spec — small edits; the code is right.
**Unclear / incorrect / suspicious:** none.

### specs/core/numeric.md
**Summary:** The shared median and quantile functions, their NaN and empty-input results, the `splitmix64` step and the three allowlist scans (new on 2026-12-08). It matches the code on every point checked: signatures, the median indices, the quickselect threshold, six quantile examples worked by hand from `quantile_of_sorted`, the 11 callers of `splitmix64`, and all 26 allowlist entries.
**Implementing code:** `crates/sfmtool-core/src/numeric.rs` (`median_in_place` :114, `quantile_of_sorted` :183, `splitmix64` :241); `numeric/tests.rs` (`MEDIAN_ALLOWLIST` :278, `QUANTILE_ALLOWLIST` :402, `ORDER_STATISTIC_ALLOWLIST` :533).
**Inconsistencies:**
  - None in the spec. `STANDARDS.md:244–246` says the line allowlist holds "lines inside the different operations listed on `MEDIAN_ALLOWLIST`"; one of the four is in `median_draw`, whose reason is "delegates" (`tests.rs:566–572`). numeric.md line 206 has the accurate wording.
**Third copies:** The rule is now written four times: the spec, `STANDARDS.md:187–258` (lines 226–246 are a near-verbatim copy of spec 184–197), `numeric.rs:23–86` (64 lines, after the link at :19–21) and `numeric.rs:156–182` (27 lines, the infinite-gap table). Shrink the two doc comments to the contract and STANDARDS to the rule plus the link. `numeric.rs:88–97` (`SELECT_MIN_LEN`) holds measurements that spec 164–165 points at; move the numbers into the spec.
**Opening:** Passes.
**Shape / prose:** no findings. A departure that works: a "which one to call" table (what the caller holds, which function, the state of the slice afterwards) directly under the signatures; worth offering in `specs/TEMPLATE.md` for utility modules.
**Checked:** Defaults 5 (0 wrong). Non-goals/deferrals 3 (0 stale).
**Recommendation:** update code (doc comments) and STANDARDS — reduce four copies to one plus contracts.
**Unclear / incorrect / suspicious:** none.

### specs/core/reconstruction/batch-triangulation-api.md
**Summary:** `triangulate_batch` and `depth_uncertainty_batch`, the point-or-bearing test, the measured noise level, the reconstruction-level wrappers, the bindings and the consumers. Signatures, struct fields, constants and binding defaults match `main`. The spec describes no error return the code lacks; the code panics on caller input in nine public functions and the spec does not say so.
**Implementing code:** `crates/sfmtool-core/src/reconstruction/triangulation.rs`, `triangulation/point_or_bearing.rs`, `point_or_bearing/ray_weight.rs`; `crates/sfmtool-core/src/analysis/{point_or_bearing.rs,reprojection_noise.rs,infinity/}`; `crates/sfmtool-py/src/analysis/{triangulation.rs,point_or_bearing.rs}`.
**Inconsistencies:**
  - Caller input that panics in public `sfmtool-core` API (the spec's signatures at 116–120, 156–162, 309–321, 337, 808–809 match the code): `triangulate_batch` (`triangulation.rs:133` `assert_eq!`, `:150,153` unchecked offsets) and `triangulate_track` (`:223`); `depth_uncertainty_batch` (`:246,251,257,271`); `bearing_score`, `fit_point_and_bearing` (`point_or_bearing.rs:400–411`); `bearing_score_batch` (`:226–227`); `fit_point_and_bearing_batch` (`:376,379,385–389`); `isotropic_ray_weights` (`ray_weight.rs:96`); `track_rays` (`analysis/point_or_bearing.rs:143`, with a `# Panics` section at :113–117). None is reachable from Python: the bindings validate first (`sfmtool-py/src/analysis/triangulation.rs:41–67`, `point_or_bearing.rs:279–326`). A fix is in progress on the branch `fix-1207b-36-analysis-batch-input-checks`, which is not on `main` at `a48df558`.
  - Lines 941–944: the Python `classify_points_at_infinity` summary keys omit `left_unusable` (`sfmr_reconstruction.rs:1774`). Lines 890–977 do not say what the batch bindings raise (`ValueError` for shapes, offsets, thresholds, `soft_l1_scale`, `sigma_px`; `IndexError` for a point index).
  - `triangulate_track` (`triangulation.rs:221`, public, used by `move_camera.rs:269`) is absent from the spec.
  - Line 22, "the v2 points-at-infinity format model … (§7)": § 7 of `sfmr-file-format.md` is "Images" and the file has no "v2" model heading.
**Third copies:** `point_or_bearing.rs:4–45` (42 lines, the model and Theory), `:232–268` (37 lines, the start sequence and round-off bound of spec 509–543), `:421–437` (17 lines, `COINCIDENT_CENTRE_TOLERANCE` with the spec's numbers) and `reprojection_noise.rs:25–43` (19 lines, the `OUTLIER_GATE` tuning). Shrink each to its contract.
**Opening:** Passes.
**Shape / prose:** Failure 5: "## The Problem" (25–54) presents a removed classifier in the present tense ("The current finite-vs-infinity test is `parallax_px = alpha_max · f_max` against a 1 px floor"; no `classify_track` exists) and ends "So the fix and the refactor are the same change"; "## Reuse map" (1284–1293, "Need | Existing piece") is a planning table. Convert or delete both. Line 31 cites `geometry/viewing_angle.rs:28` by line number.
**Checked:** Defaults 18 (0 wrong). Deferrals: 7 open questions, 0 shown stale (the naming question at 1277–1280 is still open: GLOSSARY has no row for `bearing_score`).
**Recommendation:** update code — STANDARDS § "Caller input never panics": the nine functions return an input error; then the spec's signatures and the binding's error list follow in the same PR, and "The Problem" and "Reuse map" go.
**Unclear / incorrect / suspicious:** `soft_l1_scale` is validated only in the binding; core takes zero, negative or NaN and returns `None` (`point_or_bearing.rs:269–282`).

### specs/workspace/workspace.md
**Summary:** The `.sfm-workspace.json` marker (fields, version 2 rules, refusals), the features folder name, the directory layout, the upward search and the three-step resolution of a file's recorded workspace. The version 2 rules, refusals, upward search and hash rule match, and all four test-data markers reproduce their `feature_prefix_dir` through the binding. The older narrative sections still describe a COLMAP-default workspace and contain commands the CLI refuses.
**Implementing code:** `crates/sfmtool-archive-io/src/workspace.rs` (`resolve_workspace_dir`, `find_workspace_for_path`); `crates/sfmtool-core/src/workspace/{feature_options,marker,mipmap_options,upgrade}.rs`; `crates/sfmtool-py/src/workspace.rs`; `src/sfmtool/{_workspace.py,_workspace_init_options.py,_commands/ws.py,sift/file.py}`.
**Inconsistencies:**
  - Lines 692, 725–739, 713: `sfm ws init --dsp my_project` raises `UsageError` ("--dsp … only supported for COLMAP"), because the default tool is `sfmtool` (`_workspace_init_options.py:27,125–128`); "Start with default COLMAP settings" and the `sift-colmap-…` folder comments are stale with it.
  - Lines 84, 97: the example shows `"max_num_features": 8192`, but a default COLMAP init writes `null` (`sift/extract_colmap.py:81–83`), and the example's `feature_prefix_dir` hash is that of the `null` record. Line 84 should be `null`.
  - Lines 424–429: the current `.sfmr` version is given as 16 and only `.sfmr` as rewritten by the upgrade; the version is 18, oldest read 16 (`crates/sfmtool-sfmr-format/src/types.rs:876,895`), and the upgrade also rewrites a version 3 `.kdf` (`workspace/upgrade.rs:6–11`). `ws-upgrade-command.md:8` and `format-versions.md:21` are right; link them.
  - Lines 267–272 (every command uses the recorded folder name) vs `sift/file.py:150–170` and `_commands/sift.py:184`: for a version 2 marker with no `feature_prefix_dir`, `get_sift_path_for_image` computes a name with a `colmap` default, while `sfm sift`, `_solve_setup.py:80` and `pick_images.py:438` raise a bare `KeyError`; `load_workspace_config` (`_workspace.py:279–306`) checks neither the key's presence nor its type. Lines 251–259 also omit three refusals the loader makes (`_workspace.py:276–292`).
  - Lines 624–646 restate the three resolution steps that `sfmr-file-format.md:533–555` now states normatively, and omit two of its rules (an empty `relative_path` or `absolute_path` skips its step; a reader that finds no workspace still reads the file). Lines 636–639, 652–657: "Workspace moved, `.sfmr` still inside it → Upward search" is wrong, since step 1 still succeeds, as row 655 says. Shrink to a link plus the rationale table.
  - Lines 807–808 ("a single JSON file … no hidden state beyond `.sfm-workspace.json`") vs 127–162: a workspace now has `.sfm-mipmaps/` and optionally `.sfm-named-image-lists.json`. Line 212 ("A version 1 file is refused by every command") contradicts the spec's own list at 389–403. Lines 42–43 ("written once and then left untouched") vs `sfm ws upgrade`.
**Third copies:** The workspace resolution rule is written four times (`sfmr-file-format.md:533–555`, `archive-io-crate.md:149–166`, `archive-io/src/workspace.rs:17–30`, here); the folder-name hash rule three times (spec 176–197, `feature_options.rs:220–235`, the binding's doc).
**Opening:** Passes.
**Shape / prose:** Failure 7: line 18 "there are many ways that spurious solutions can sneak in" → "a spurious solution can be accepted at any of them"; line 7 "easy and fun" → "lets you rerun a stage without repeating options or paths". Failure 2, mild: no interface section; code pointers are scattered (185, 362, 583) and `marker.rs` is never linked from the field table.
**Checked:** Defaults 24 (3 wrong). Non-goals/deferrals 5 (2 stale). Test-data markers 4 (all match).
**Recommendation:** update spec for the examples, numbers and the duplicate resolution section; update code — STANDARDS § "Caller input never panics": refuse a version 2 marker without a string `feature_prefix_dir` at load.
> _Status (2026-12-09): **Partially done** — `load_workspace_config` refuses a version 2 file with no `feature_prefix_dir` or a non-string one, naming the file and the field, so `sfm sift`, `sfm solve` and `sfm pick-images` stop with that message rather than a `KeyError`, and `get_sift_path_for_image` no longer falls back to a `colmap` folder name inside a workspace; `workspace.md` lists every refusal the loader makes, its session examples run as written (`--feature-tool colmap` with `--dsp`, `sift-colmap-dsp-…` folders, `sfm explorer`), as does the `--dsp` example in `sfm ws init --help`, the marker example records `max_num_features: null`, which hashes to its `feature_prefix_dir`, the upgrade paragraph links `ws-upgrade-command.md` and `format-versions.md` instead of giving version numbers, the resolution section links `sfmr-file-format.md`'s rule and keeps a corrected scenario table, and the stale statements and the two mannered sentences are rewritten, branch `fix-1208-07-workspace-marker-checks`. Open: the item below, the missing interface section and the link to `marker.rs` (Failure 2), and the third copy of the folder-name hash rule._
**Unclear / incorrect / suspicious:** `format-versions.md` covers six formats and not `.sfm-workspace.json`. workspace.md 151–153 argues that `mipmap_options` needs no new marker version because an unaware reader "misreads nothing", while AGENTS.md says "even a new optional entry … changes the format's version". Either `format-versions.md` says the marker is outside its scope or the marker follows it.
> _Status (2026-12-09): **Needs decision** — whether `.sfm-workspace.json` follows `format-versions.md` (so a new optional key such as `mipmap_options` changes its version), or `format-versions.md` says the marker is outside its scope; nothing is changed for it yet, branch `fix-1208-07-workspace-marker-checks`._
### specs/formats/sfmr-file-format.md
**Summary:** `.sfmr` version 18: container, metadata, cameras, images, points, tracks, patch surface, measurements, hashes and versions. The sections the fix round rewrote match the format crate rule for rule (the workspace rule, the stray-entry rule, the six per-image adjustment rules with the new rolling-shutter one, the sampler, the blur-matched score with all its constants, `reference_observations`, `point_constraints`), and every 2026-11-14 § 6 status line holds. The reader accepts versions 16 to 18 (`read.rs:43–54`), as the spec says. What remains: one invalid example, one undefined reading, some implementation names in the format proper, and a 533-line Implementations section.
**Implementing code:** `crates/sfmtool-sfmr-format/src/{read,write,verify,types,tied_entries,patch_normals,patch_surface}.rs`; `crates/sfmtool-archive-io/src/workspace.rs:41`; `crates/sfmtool-core/src/camera/sampler.rs:139–187`, `camera/remap.rs:550–572`; `crates/sfmtool-core/src/patch/{pair_sharpness.rs:146–165,blur_matched/}`.
**Inconsistencies:**
  - Lines 2747–2752: the `tracks/metadata.json` example shows `"has_feature_indexes": true` with `"has_keypoints_xy": false`. Lines 2772–2776 say the flag is `true` in every version 17 or 18 file, and the reader refuses that file (`read.rs:1091–1097`; verifier `verify.rs:1415–1422`). Set the example to `true`.
  - Lines 3697–3699 (an `embedded_patches` file with `has_keypoints_xy: false` fails verification) vs `read.rs:1086–1090`: the reader accepts it, because `is_embedded ||` short-circuits the flag. Either the reader refuses it too or the spec says a reader ignores the flag in that mode.
  - Lines 56–62 list five version constants; `types.rs:890` has a sixth (`SIFT_FILES_KEYPOINTS_FORMAT_VERSION`, 17), which gates the rule at 85–97.
**Third copies:** none in the format crate; its doc comments are contract plus a pointer.
**Opening:** Passes.
**Shape / prose:** Failure 6:
  - *Deferred meaning.* The "ZNCC self-similarity ellipse" is never defined in the format, yet three columns store it (3100–3102) and the blur-matched rule is built on it (3236–3239). Lines 3222–3226 give only the overlap rule and link `../core/patch/zncc-self-similarity-radius.md`; 2798–2806 name the `score_window` values (`uniform`, `gaussian`, `gaussian_disk`), `score_window_sigma`, `noise` and `relative_tolerance` through the same link. Restate in the format what surface the ellipse is fitted to and at what level, when an axis is "at least", the three window shapes and the unit of sigma.
  - *Implementation names in § Format versions:* 46–49 ("`read_sfmr`, `read_sfmr_metadata`, … `SfmrError::VersionNoLongerRead`, which the Python bindings raise as `OSError`") → "Every reader refuses it with this message, and a verifier reports it as the file's one error"; 56–62 (constants, `types.rs` link) → Implementations; 90–92 ("`SfmrReconstruction::load` builds it … `save` reads it") → "a consumer that has the `.sift` files supplies the column from them; a writer refuses to write without it"; 121, 149 "`sfm ws upgrade`" → "a read followed by a write".
  - *Elsewhere in the format proper:* 388 "refused by `read_sfmr`" → "by a reader"; 1020–1021 and 2343 name `sfmtool_archive_io::validate_image_name` and `sfmtool_sfmr_format::patch_frame_is_stored` (delete; the prose is the rule); 2270–2271 "In memory, and to Python, the normals stay `(N, 3)`" and 1697–1700, 1709 (`ImageReadings::coherence`, `sfm pick-images`, `sfm xform --minimal`) → Implementations; 2677–2681 quotes a naming rule from `AGENTS.md`; 3401 "`u32::MAX`" → `0xFFFFFFFF`.
  - *Implementations is not short.* It runs 3752–4284 (12% of the spec) and holds writer catalogues (reprojection errors 3955–4010, reference observations 4056–4097, readings 4109–4171) that belong in the owning `specs/core/` and `specs/cli/` specs. The format proper resumes after it (Point ID 4285, World-Space Unit 4396, Version History 4451).
  - *Inline "not yet".* 3284–3286: "The writers that do not yet keep to this … are listed in [the draft]" → "A writer that carries a row across a change of the patch's surface without reading it again breaks this rule; [draft] tracks them."
  - Failure 7: 645 "for what a caller pays" → "for what it costs a caller"; 3207 "the sampler half falls to the writer" → "the writer that renders the bitmaps is responsible for the sampler half"; 2057, 2087 "measured from nowhere" → "measured from no image".
**Checked:** Defaults 14 (0 wrong). Non-goals/deferrals 4 (0 stale). Check-6 hits: 14 outbound links and 26 identifier lines outside Implementations, 12 sentences found to be findings.
**Recommendation:** update spec — fix the example, define the ellipse and windows in the format, move the remaining names.
> _Status (2026-12-09): **Partially done** — the `tracks/metadata.json` example sets `has_keypoints_xy` to `true` and carries the `patch_visibility_coding` that the `points3d/metadata.json` example's patch surface requires; the reader now refuses an `embedded_patches` file whose `has_keypoints_xy` is `false`, in every version, as the verifier does, and the spec says so beside the flag; § Format versions lists `SIFT_FILES_KEYPOINTS_FORMAT_VERSION`, branch `fix-1208-05-sfmr-stray-and-embedded-flags`. Still open: defining the ZNCC self-similarity ellipse and the score windows in the format, moving the implementation names out of the format proper and shortening Implementations, the inline "not yet" at 3284–3286, the Failure 7 phrases, and the second-entry question below._
>
> _Status (2026-12-09): **Partially done** — the shape and prose items: new § "The self-similarity ellipse" and § "The score window" under Observation readings define what a writer computes for the ellipse columns and the scores (the surface, the level, the ellipse, the "at least" rules, the three windows and the unit of sigma), linking the core spec for why; the implementation names in § Format versions and the format proper went to Implementations, and the `AGENTS.md` quote became a link; the reference-observation writer catalogue moved to `core/patch/reference-view.md` § "How each writer keeps the reference column true", and the observation-readings writer list became one link per writer to the spec that already describes it (`merge-command.md` gained the cleared scores); the inline "not yet" and the four Failure 7 phrases are rewritten, branch `fix-1208-12-sfmr-spec-shape`. Still open: the reprojection-error writer catalogue stays in Implementations, since no spec owns `recompute_point_errors`; moving the version constants at 56–62 to Implementations, left in place because PR #1576 edits those lines to add the sixth constant; and the example, the `has_keypoints_xy` reader check and the stray-entry question, which are on PR #1576._
**Unclear / incorrect / suspicious:** The stray-entry rule (381–394) is justified by "a section's hash covers only the entries its rules call for", but it fires only when a flag says the file holds none (`tied_entries.rs:95–100`), and the verifier hashes entries by their expected names (`verify.rs:1271–1289`). A second entry of a known stem with another count (for example `tracks/observation_confidence.999.uint8.zst` beside the real one, with the flag set) is outside every hash and unreported; only the normals close this (`patch_normals.rs:52–60`). Needs a decision. The current version is 18 and `drafts/sfmr-v18-patch-surface.md` holds only what is unbuilt, none of it format-crate work.
> _Status (2026-12-09): **Needs decision** — the choice, for `.sfmr` and `.matches` alike (see PR #1571): (a) a reader refuses and a verifier reports any entry whose stem the format defines but whose name differs from the one the metadata gives, so each defined stem appears at most once, under its expected name; (b) such an entry is ignored like an unknown entry, and the spec says so; or (c) leave it as it is. No code changed for it on branch `fix-1208-05-sfmr-stray-and-embedded-flags`._
> _Status (2026-12-09): **Done** — maintainer chose (a); in `.sfmr` and `.matches` a reader refuses, and a verifier reports as one finding per entry, an entry of a stem the format defines whose name is not the one the metadata gives (a second entry beside the expected one, or one with another count, shape or dtype), from the entry names alone through the new `sfmtool_archive_io::misnamed_entries`; both format specs state the rule beside the stray-entry rule, with no format version change, branch `fix-1208-17-refuse-second-known-entry`._
>
> _Status (2026-12-10): **Partially done** — the six version constants and their `types.rs` link moved from § Format versions to Implementations, beside the refusal's function and error names, and § Format versions now gives each version as a number and names no implementation, branch `fix-1208-21-format-spec-items`. Still open: the reprojection-error writer catalogue stays in Implementations, since no spec owns `recompute_point_errors`._

### specs/formats/camrig-file-format.md
**Summary:** The `.camrig` archive: six data members, the pattern grammar, the `spherical_tiles` rule, the COLMAP mapping. Entry list, dtypes, shapes, hash order and the version range (2 to 2) match. The new `spherical_tiles` rule matches key by key and type by type (`types.rs:157–186`), is applied by read, write and verify through `CamRigData::validate` (`read.rs:75–79`, `write.rs:21–25`, `verify.rs:88–92`) and is tested through all three (`tests.rs:632–674`).
**Implementing code:** `crates/sfmtool-camrig-format/src/{types,read,write,verify,pattern}.rs`; `crates/sfmtool-core/src/spherical/tile_rig/camrig.rs`.
**Inconsistencies:**
  - Lines 236–255 (constraints) omit two rules the code enforces: a camera with `width` or `height` of 0 is refused (`types.rs:337–345`), and so are an empty pattern and one whose second byte is `:` (`pattern.rs:163–173`). Line 244 says "unit length (within tolerance)"; the tolerance is `1e-6` (`types.rs:349`), which another writer needs to conform.
  - Line 162 (`rig_attributes`: object) vs `types.rs:255–360`: `validate` does not check that it is an object for a rig type other than `spherical_tiles`, so `"rig_attributes": 3` reads.
  - Lines 529–531 ("checks … on read, write and verify"): `read_camrig_metadata` (`read.rs:53–61`) checks only the version.
**Third copies:** `crates/sfmtool-core/src/spherical/tile_rig.rs:176–180` says `half_fov_rad` is the nearest-neighbour gap times `overlap_factor / 2`; the body (`:254`) and spec 549–552 use the coverage angle times `overlap_factor`. The doc comment is stale.
**Opening:** Passes; it still names `sfm insv2rig` and `sfm pano2rig` (8–9).
**Shape / prose:** Failure 6: § Format versions (50–54, 60–63) names `read_camrig`, `read_camrig_metadata`, `CamRigError::VersionNoLongerRead`, "the Python bindings raise as `OSError`", `SphericalTileRig.read_camrig`, `verify_camrig`, three constants and a `../../crates/` link → Implementations; the format says "a reader refuses it before parsing anything else; a verifier reports it as the file's one error". Lines 58, 559 "this build reads" → "a reader reads".
**Checked:** Defaults 2 (0 wrong). Non-goals/deferrals 0.
**Recommendation:** update spec (the rule gaps; names out of Format versions); update code — STANDARDS § "Every file format has the same I/O shape" (validated in its format crate): check that `rig_attributes` is an object.
> _Status (2026-12-09): **Done** — a new `CamRigMetadata::validate` checks the rules that concern `metadata.json` alone (version, both counts at least 1, `rig_attributes` a JSON object, the `spherical_tiles` keys); `CamRigData::validate` runs it first, so write, `read_camrig` and `verify_camrig` refuse a `rig_attributes` that is `null` or not an object for every rig type, and `read_camrig_metadata` now applies it too (no writer in the tree and not `kerry_park.camrig` produces such a file, and the spec already called it invalid, so the version stays 2); the constraints list states the object rule, the camera width and height of at least 1, the non-empty pattern and the `:` second byte, and the quaternion tolerance as a norm within `1e-6` of 1, which a NaN quaternion now fails too; § Format versions says "a reader" and "a verifier", with the function, error, constant names and the unsupported-version message moved to Implementations, and the Version history says "a reader reads"; the `SphericalTileRig::new` doc comment states the coverage angle times `overlap_factor` and points at the spec. The opening's `sfm insv2rig` and `sfm pano2rig` are still commands, so it stands. Branch `fix-1208-06-camrig-attributes-object`._
**Unclear / incorrect / suspicious:** none.

### specs/formats/kdf-file-format.md
**Summary:** The `.kdf` index: metadata, chunk layout, origins, corpus addressing, the hash tree, what open and full verification check. Metadata rules, the `chunk_layout` legend, the version range (3 to 4) and the refusal message match. The verifier text (581–616) matches `sfmtool_kdf_format::verify_kdf(path)` and the `sfmtool.fileio` bindings (`crates/sfmtool-py/src/fileio/kdf.rs:427–432`) except in the two cases below.
**Implementing code:** `crates/sfmtool-kdf-format/src/{types,read,verify,upgrade,write}.rs`; `crates/sfmtool-py/src/fileio/kdf.rs`.
**Inconsistencies:**
  - Lines 614–616 ("A damaged frame that no longer decodes is such an `Io` error") vs `read.rs:1723–1724`: a single-frame `.zst` entry that fails to decode is `InvalidFormat("zstd decode failed …")`, which `verify_kdf` returns as `(false, [message])` (`verify.rs:43–45`); only a corpus block frame (`read.rs:28–38`) is `Io`. The code has two outcomes and the spec states one; no test covers either.
  - Lines 36–38, 50–52 ("refuses a file of any other version … with one message"; "checked as soon as `metadata.json.zst` is decoded") vs `read.rs:1343–1355`: the whole `Metadata` struct is deserialized, and `format` and `metric` checked, before the version. A newer file that changes a required field's type is refused with a JSON error instead. The camrig and sift readers read `version` from the raw JSON first (`sfmtool-camrig-format/src/read.rs:42–45`).
  - Line 154 (`target_chunk_bytes`: positive integer): no reader check; 0 is accepted.
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** Failure 6: § Format versions (47–50, 54–59) names `KdfFile::open`, `read_kdf_workspace`, `read_kdf_version`, `upgrade_kdf`, `verify_kdf_counts`, `KdfError::InvalidFormat`, `LazyKdForest`, `verify_kdf`, two constants and a crates link → Implementations. Lines 468–472 ("The ZIP dependency indexes the central directory by filename, so opening separately counts its raw file records") describe this library's reader; the format rule is "a reader rejects a central directory that names an entry twice". Line 631 "This build writes version 4" → "a writer writes".
**Checked:** Defaults 2 (0 wrong). Non-goals/deferrals 0.
**Recommendation:** update code — read `version` before the typed parse, as `format-versions.md` describes the refusal; give an undecodable frame one verifier outcome; then update spec.
> _Status (2026-12-09): **Done** — every `.kdf` metadata reader (`KdfFile::open`, `read_kdf_workspace`, `read_kdf_version`, `upgrade_kdf`, the verifiers, and `kdf_summary`, which checked no version before) reads `version` from the JSON before the typed parse, so a newer file that retypes a required field is refused with the version message; a zstd frame that does not decode, a single-frame entry or a corpus block, is now one outcome, an `Io` error of kind `InvalidData` naming the entry or block, which `verify_kdf` raises as the other formats' verifiers do for an entry that does not decode (`python-bindings.md` § "Format errors"); the reader refuses `target_chunk_bytes` 0; § Format versions states the rule and moves the function, error and constant names to Implementations, the duplicate-entry paragraph states the format rule, and Version History says "a writer writes"; tests cover each, in Rust and Python, branch `fix-1208-04-kdf-version-first`._
**Unclear / incorrect / suspicious:** none.

### specs/formats/sift-file-format.md
**Summary:** The `.sift` archive: seven entries, `image_to_gray`, the two image readings, hashes, feature order. Entries, dtypes, hash order, the version range (2 to 2), messages and constants match. Its Format versions section keeps every implementation name under Implementations, which is the form the camrig and kdf specs should follow. Two validation statements do not hold.
**Implementing code:** `crates/sfmtool-sift-format/src/{types,read,write,verify}.rs`; `crates/sfmtool-core/src/features/sift/{gray,image_readings}.rs`; `crates/sfmtool-core/src/workspace/feature_options.rs`.
**Inconsistencies:**
  - Lines 535–542 ("`validate_sift_data`, which `write_sift` calls first and `verify_sift` applies too, refuses … an array whose shape disagrees with `feature_count` or the thumbnail edge") vs `verify.rs:49,83–96`: `verify_sift` applies only `check_content` and reads each array with no length check (`sfmtool-archive-io/src/lib.rs:165–170`). A file whose entry length disagrees with its name, with its hashes recomputed, verifies as valid. Code wrong.
  - Lines 241–246, 688–690 (readings "finite and not negative"; `image_to_gray` required) vs `read.rs`: the readers call neither `check_content` nor `validate_*`, so they accept a version 2 file with no `image_to_gray` or a negative `sharpness`; only write and verify refuse it (`write.rs:61,69–91`). The spec states this as the design at 527–535 ("A writer is stricter").
  - Line 132 (`formula`: string, required): the code also requires it non-empty after trimming (`write.rs:114`).
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** Failure 6: 505–506, "by the one function `sfmtool_core::workspace::feature_prefix_dir`" → Implementations. Lines 611–615, "**16-bit images do not yet follow the definition.**", is an inline not-yet marker with no amendment draft (still true: `crates/sfmtool-core/src/camera/image.rs:160`); AGENTS.md asks for a present-tense sentence plus a draft linked both ways. Lines 485–488 ("When writing a `.sfmr` file, the thumbnail is copied…") is an operation → "the `.sfmr` thumbnail edge equals this one".
**Checked:** Defaults 6 (0 wrong). Non-goals/deferrals 3 (0 stale).
**Recommendation:** update code — STANDARDS § "Every file format has the same I/O shape" (each format is validated in its format crate): the verifier checks each decoded length against its entry name, and the readers apply `check_content`; then update spec.
> _Status (2026-12-09): **Done** — `verify_sift` reports each binary entry whose decompressed length is not the one its name gives, one reason per entry; every `.sift` reader reads `feature_tool_metadata.json` and applies `check_content`, so a version 2 file with no `image_to_gray` or a negative reading is refused with `SiftError::InvalidMetadata` (no writer or checked-in file in the tree produces one, and the spec already called such a file invalid, so the version stays 2); the "writer is stricter" statement is gone, and `sfm inspect` refuses such a file with the reader's message instead of printing `Image readings: invalid (...)`; the spec says `formula` is non-empty after trimming, moves `feature_prefix_dir`'s function name to Implementations, states the thumbnail edge as a fact, lists `sift-sfmtool` (the default) among the `{feature_type}` names, and replaces the 16-bit "not yet" marker with a present-tense sentence and [`specs/drafts/sift-16-bit-inputs-amendment.md`](../specs/drafts/sift-16-bit-inputs-amendment.md), branch `fix-1208-02-sift-verify-content`._
**Unclear / incorrect / suspicious:** The `{feature_type}` list (79–86) omits `sift-sfmtool`, this library's own extractor (`feature_options.rs:181`); the generic `sift-{tool}` line covers it.

### specs/formats/sfmtool-camera-models.md
**Summary:** `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`: the B-spline radial correction, the gauge, the monotonicity invariant, parameter names, the per-image radial correction and the reading rules. The serialization rules match rule for rule (`registry.rs:409–500`; `intrinsics.rs:1185–1225`).
**Implementing code:** `crates/sfmtool-core/src/camera/intrinsics/registry.rs`; `camera/intrinsics.rs` (`check_adjustment`, `DISTORTION_EPS`); `camera/distortion/bspline.rs`.
**Inconsistencies:**
  - Lines 15–17 ("**Beta:** the parameterization may still change … A `.sfmr` file carrying these models may therefore need to be regenerated across releases") vs `format-versions.md` § "When a format's version changes": a changed meaning changes the `.sfmr` version, with a reader conversion. The checked-in ground truths hold these models. Say a change to the basis, knots or names is a `.sfmr` version change, or delete the note.
**Third copies:** none that is a finding.
**Opening:** Passes.
**Shape / prose:** Failure 6, mild, 150–157: "the implementation reproduces the base model's projection … **bit for bit**. That is the promotion contract" is a property of this library's kernels; the format statement is "with the identity spline the model is the base model".
**Checked:** Defaults 2 (0 wrong). Non-goals/deferrals 1 (the Beta note).
**Recommendation:** update spec.
**Unclear / incorrect / suspicious:** `CameraIntrinsics::with_adjustment` (`intrinsics.rs:1018–1025`) is public and panics on a bad adjustment, with a `# Panics` section, though `check_adjustment` (:1185) returns the error (STANDARDS § "Caller input never panics", backlog).
### specs/core/camera/view-region-pyramids.md
**Summary:** Pyramids that hold only the rectangle of each level a read takes: the tiled photograph, the kernel call's region pool, the kept regions, the tile path and the render entry points (new since the last audit). The interface block, constants, path-choosing order, margin arithmetic and memory bounds match the code, and every entry point takes `&Progress`. The two drafts it grew from were folded in and deleted by #1426; nothing links them.
**Implementing code:** `crates/sfmtool-core/src/camera/image/regions.rs`; `camera/sampler/{regions,pool,source,tile_window,grid}.rs`; `camera/remap/texels.rs`; `camera/tiled_photograph.rs`; `reconstruction/bulk_point_order.rs`; `crates/sfmtool-py/src/patches/{views.rs:70,view_tile.rs:165}`.
**Inconsistencies:**
  - Line 170: the window is given as `(2 + 2 · border)²` with no limit; `read_source_samples` refuses a `border` over 1 (`sampler/source.rs:560`). Line 169 names only the `None` refusals; `sample_source_grid` also returns `OutOfRange` for a window whose `size²` overflows and for `GridPoints::Pixels` with `resolution` 0 (`source.rs:471–478`). Code right.
  - Lines 362, 369 ("3.1 MB per rayon thread, 99 MB on 32 threads"): `REGION_POOL_BYTES_PER_THREAD` is 3,145,728 bytes (`pool.rs:13`), so 32 threads is 100.7 MB (96 MiB).
  - Testing (499–559) does not name `source/held_tiles_tests.rs` (308 lines). The interface block uses seven types it does not declare and omits `RegionPool::capacity` (`pool.rs:86`).
**Third copies:** `reconstruction/bulk_point_order.rs:4–21` (18 lines) restates spec 246–266 nearly sentence for sentence and does not link the spec; shrink to the ordering contract plus a link.
**Opening:** Passes on its first three sentences.
**Shape / prose:** Failure 4: lines 16–49 of the opening are one 34-line run listing every caller and the entry point it uses, which needs editing whenever a kernel is added. Move it to a "Callers" list after the Rust API.
**Checked:** Defaults 7 (0 wrong). Non-goals/deferrals 0 (the spec has none).
**Recommendation:** update spec — two refusals, one figure, one test file and the caller list.
**Unclear / incorrect / suspicious:** STANDARDS § "Caller input never panics", candidates for the hygiene backlog: `SourceSamples::window(k)` and `fractions(k)` index by a caller's `k` unchecked (`source.rs:517–527`), and `GridPoints::len()` and `at` compute `size * size` and `first + k` unchecked (`grid.rs:51,66`). Lines 246–248 read as the full list of parallel point loops ("all three kernels"); `fill_surface_gaps` (`bench/fill_surface_gaps.rs:836`) runs a `par_iter` over sites without `BulkPointOrder`. Say why it is outside the rule or give it the order.

### specs/core/camera/photograph-cache.md
**Summary:** The process-wide cache of photograph tiles keyed by path, under a byte budget and a build budget, including out-of-core photographs read from mip level files. Re-read in full because the design changed after the 2026-11-14 reading (tiles, `PhotographCacheOptions`). Every signature, type, field and default in the interface block matches, as do the eviction order, staleness and the counters traced. No public method can panic on its arguments, and every call that can decode or build takes `&Progress`. The drift is in which callers the spec describes.
**Implementing code:** `crates/sfmtool-core/src/camera/photograph_cache.rs` and `photograph_cache/{tiles,pixels,files,build}.rs`; `machine.rs:183`; `crates/sfmtool-py/src/photographs.rs:193`; viewer `state.rs:1178`, `state/photograph_requests.rs`, `state/edits/`.
**Inconsistencies:**
  - Lines 334–337, 343–346, 737–751 present `peek_state` as what "a caller that starts a decode on a miss needs" and `get_tile`, `view_region_pyramid` and `get_level` as "a kernel's reads". None of these, nor `peek`, has a caller outside tests in `crates/` (only the `#[cfg(test)] impl AppState` helpers at `sfm-explorer/src/state.rs:2298,2333`); kernels read through `CachedTiles::read` and panels through `peek_tile` / `try_decode_tiles`. Remove the five or say they serve tests.
  - Lines 1068–1069 ("Background steps") omit the four whole-reconstruction edits that decode through `get_many` (`sfm-explorer/src/state/edits/{refine_all_normals.rs:327–337,refit_all_points,patch_surfaces,fill_surface_gaps}.rs`).
  - Three doc comments have drifted from a spec that is right: `photograph_cache.rs:1573–1576` (`insert`: "until one of them is evicted"; the spec's "every tile" is what `SlotData::kept` does, `:766`); `photograph_cache/tiles.rs:518` (links `display_thumbnail_row`; the caller is `photograph_thumbnail_row`); `sfm-explorer/src/state.rs:773–790` (describes the earlier design).
  - Line 50, "762 MiB as a pyramid of six levels": the cache builds `full_levels`, 14 for that size (spec 394). Line 550, "16 GiB, the tiles of about 490 photographs": 16 GiB over the spec's own 33.4 MB is 514; 490 mixes MiB and MB.
**Third copies:** `photograph_cache.rs:475–491` (`READ_SPARING_SHARE`, 17 lines) repeats the measurements of spec 477–495. The struct, `get` and `get_many` docs (`:951–996`, `:1264–1315`, `:1413–1454`; 140 lines) are contract but long, and the three drifted comments above show these copies are not kept in step. Shrink to contract plus link.
**Opening:** Passes (the 2026-12-08 rewrite holds).
**Shape / prose:** Failure 4: Testing (1335–1674, 340 lines) lists every test case in prose; one sentence per test file on what it proves would serve the reader. A departure that works: "Why it exists", before the Rust API, gives the measured case that shaped the design; worth offering in `specs/TEMPLATE.md` for caches, pools and budgets.
**Checked:** Defaults 17 (0 wrong). Non-goals/deferrals 5 (0 stale).
**Recommendation:** update spec for the reader list and the two figures; fix the three doc comments; discuss the five public methods only tests call.
> _Status (2026-12-09): **Partially done** — the three doc comments are fixed: `insert` says `get` answers with the inserted tiles until every one is evicted and that a read of a tile evicted before then decodes the file, as the spec does, and links the spec; `coarsest_level` links `photograph_thumbnail_row`, its caller; `AppState::photographs` is cut to what the cache holds, who reads through it, its keying and its lifetime, with a link to § "In the viewer" in place of the earlier design's level-0 texture, CPU sampling and whole-photograph eviction, branch `fix-1208-16-wrong-doc-comments`; the reader list, the two figures, the `READ_SPARING_SHARE` copy, the long struct, `get` and `get_many` docs, the five test-only methods, the Testing section's length and `read_layout`'s missing `Progress` are open._
**Unclear / incorrect / suspicious:** `read_layout` (`photograph_cache/pixels.rs:63`) takes no `Progress` and, when the mipmap is not current, reads the whole original with `std::fs::read`; not timed on a large file.
### specs/formats/matches-file-format.md
**Summary:** The `.matches` archive: the images section, the pairwise or cluster backbone, the optional `cluster_patches/` and `two_view_geometries/`, hashes, constraints and versions. All 31 entry names and dtypes, the legends, the hash order and the stated constraints match the crate. The byte order of the hash columns is stated wrongly, four validity rules and a stray-entry rule are missing, and the format proper names this library in several places.
**Implementing code:** `crates/sfmtool-matches-format/src/{entries,types,read,write,validate,verify,cells,select}.rs`; `crates/sfmtool-py/src/fileio/{matches,matches_file}.rs`; `crates/sfmtool-archive-io/src/lib.rs`.
**Inconsistencies:**
  - Lines 395, 401 ("`uint128` (little-endian, 16 bytes per hash)") vs `crates/sfmtool-archive-io/src/lib.rs:848–856` (`parse_hash_bytes` = `u128::to_be_bytes`, "the 16 bytes a digest column stores"), `src/sfmtool/feature_match/_db_populate.py:126–129` (`bytes.fromhex(...)` copied into the column) and `archive-io-crate.md:200–202` ("most significant first, the order a digest column stores"). Each digest is stored most significant byte first; the reader confirmed it on the first 16 bytes of `images/image_file_hashes` in `seoul_bull_sculpture_ground_truth_v02.sfmr`. Code and files right, spec wrong. The same phrase is at `sfmr-file-format.md:1308,1319,1331` and `kdf-file-format.md:228–229`.
  > _Status (2026-12-09): **Done** — the five `uint128` data-type lines in `matches-file-format.md` and `sfmr-file-format.md`, the `image_file_hashes` format line, and the two `kdf-file-format.md` rows now say most significant byte first and link to `archive-container.md`, branch `fix-1208-01-digest-byte-order`._
  - *Read from both functions, not run:* the reader refuses four things the verifier only hashes: `images/metadata.json` `image_count` ≠ the top level's; a names count ≠ `image_count`; `image_pairs/metadata.json` counts ≠ the top level's; a `config_types` string outside the ten names (`read.rs:198,206,303,309,563` vs `verify.rs:332–338,403–404,1099–1100`). So `verify_matches` can report valid a file `read_matches` refuses. The spec states "must equal" for clusters (515–516), `cluster_patches` (671) and the two-view geometries (1023) but not for these.
  - The spec has no stray-entry rule (`sfmr-file-format.md:386–394` and `kdf-file-format.md:204` have one), and the code behaves three ways: `read_matches` decodes every archive entry (`archive-io/src/lib.rs:484–513`), so an unknown entry that is not zstd fails the read and one that is zstd is ignored; `verify_matches` reports entries under an absent section's prefix and unpaired `member_cell_*` entries (`verify.rs:48–150,769`); any other unknown entry is neither hashed nor reported.
  - Lines 176–179 tag four per-cell entries "(Optional, v8+)" while the only version read is 10 (`types.rs:77,82`); `format-versions.md` says the tag goes when no version still read lacks the entry. Line 1075 ("Implementations SHOULD validate" the inlier subset) vs `validate.rs` `inlier_errors`, run by writer, reader and verifier, and the spec's own Ordering Requirement 3 → MUST.
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** Failure 6 (7 outbound links and 1 pattern hit outside Implementations; 5 findings, 4 of them names the patterns do not match): § Format versions (93–98, 104–107) names `read_matches`, `read_matches_metadata`, `read_matches_image_names`, `MatchesError::VersionNoLongerRead`, "the Python bindings raise as `OSError`", `MatchesFile`, `verify_matches`, three constants and a `types.rs` link → "a reader" / "a verifier", names to Implementations; 374 "the readers (`read_matches_image_names` among them)" → "a reader"; 388–390 defines the image name order by a link to `archive-io-crate.md` → define it here; 708 "the SfM Explorer's cluster-patches never runs it and omits the key" and 35 "(`sfm match --cluster`)" → "a writer that does not run the per-cell refinement omits the key"; 759 `MAX_PATCH_ELONGATION` (the inline "more than 16 times" is enough). Failure 7: 574 "which members the vet admitted" → "which members passed vetting"; 419 "has that metadata at hand" → "has already read that metadata"; 1337 "coexist naturally" → "can both exist"; 1340 "you never touch the original" → "the original file is not modified".
**Checked:** Defaults 8 (0 wrong). Entries 31 (0 wrong). Non-goals/deferrals 2 (0 stale).
**Recommendation:** update spec (byte order, the four rules, a stray-entry rule, stale tags, names to Implementations); update code — STANDARDS § "Every file format has the same I/O shape": the verifier checks the four rules the reader does.
> _Status (2026-12-09): **Done** — `verify_matches` now reports the four rules `read_matches` refuses, through checks in `validate.rs` that both call, and the spec states them as "must" rules; `.matches` has the `.sfmr` stray-entry rule (an entry of a known stem in a section the metadata rules out is refused and reported, naming the entry; an entry of an unknown stem is read as absent, not decompressed and not hashed); the "v8+" tags, the SHOULD, the implementation names in the format proper, the image name order by link, the four mannered phrases and the "reports every one" sentence are fixed. No format version change: the rules refuse only files that broke the spec's rules or that no writer produces. The byte order is PR #1567's. Branch `fix-1208-03-matches-verify-rules`._
**Unclear / incorrect / suspicious:** Line 1530 says "`verify_matches` reports every one", while each check family stops at its first finding (`validate.rs` module doc).

### specs/formats/format-versions.md
**Summary:** When a format's version changes, what a version change consists of, the read window and how a version is dropped. Audited as claims about the tree; every one holds except a release name.

| format | current | reader accepts | spec says | v0.4.1 wrote | verdict |
|---|---|---|---|---|---|
| `.sfmr` | 18 | 16–18 | 18 / 16; sections 16→17, 17→18 | 16 | consistent |
| `.matches` | 10 | 10 | 10 / 10 | 10 | consistent, except the stale "v8+" tags |
| `.sift` | 2 | 2 | 2 / 2 | 2 | consistent |
| `.camrig` | 2 | 2 | 2 / 2 | 2 | consistent |
| `.kdf` | 4 | 3–4 | 4 / 3; section 3→4 | 3 | consistent |
| `.sfmr-patch.json` | 1 | 1 | 1 / 1 | (crate absent) | consistent |

`sfm ws upgrade` converts `.sfmr` 16 and 17 → 18 and `.kdf` 3 → 4 (`src/sfmtool/_commands/ws.py:484–487`), as `ws-upgrade-command.md` says. Each crate has refusal tests for newer, zero and dropped versions. The ten checked-in `.sfmr` files are at 16, 17 or 18.
**Implementing code:** the version constants in each format crate's `types.rs`; `check_version` in each `read.rs` (`json.rs:112` for the patch file, `sfmtool-kdf-format/src/read.rs:1350`).
**Inconsistencies:**
  - Lines 227–228 ("sfmtool 0.5 did: its reader refuses a version 9 file") vs `pyproject.toml:10` (`version = "0.4.1"`) and `git tag` (newest `v0.4.1`): no 0.5 release exists. → "the release after 0.4.1 does".
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** no findings. `camrig-file-format.md:556` titles its section "Version history" where the rule and the other five specs say "Version History". The `.sfm-workspace.json` marker and the mip level file's APP15 record each carry a version and are not named here, in scope or out (see the workspace and mipmaps sections).
**Checked:** Defaults 12 (0 wrong). Non-goals/deferrals 0.
**Recommendation:** update spec (one sentence; say whether the marker and the mip record are in scope).
**Unclear / incorrect / suspicious:** none.
> _Status (2026-12-10): **Partially done** — the dropping of `.matches` version 9 says "the release after 0.4.1 does" in place of the sfmtool 0.5 that does not exist (the newest tag and `pyproject.toml` are 0.4.1, and the reader in the tree refuses a version 9 file with the message naming 0.4.1); `camrig-file-format.md` titles its section "Version History", and its one link to it uses that text (the `#version-history` anchor is unchanged, and nothing else links to the section), branch `fix-1208-21-format-spec-items`. Still open: whether this spec covers the `.sfm-workspace.json` marker and the mip level record, which waits on a maintainer._

### specs/formats/archive-container.md
**Summary:** The container the five archive formats share: STORE-method ZIP, zstd entries with `.zst` / `.frames` suffixes, compact JSON, little-endian arrays, shape-and-dtype entry names, XXH128 composition. Seven container rules were compared with the crate; one is wrong.
**Implementing code:** `crates/sfmtool-archive-io/src/lib.rs` (`write_json_entry`, `write_binary_entry` :684,705; `json_entry_bytes` :667; `SectionDigests::push` :86; `format_hash` / `parse_hash` :823–856; `DecodedEntries` :463–548).
**Inconsistencies:**
  - Lines 136–137 ("Numeric data is always little-endian …") with 152–153 (`uint128` listed as an element type) vs `lib.rs:848–856`: a digest column's 16 bytes are most significant first. A second implementation following the spec would reverse them. Add the exception beside the "two byte orders" note (200–202), which covers only a digest folded into another hash.
  > _Status (2026-12-09): **Done** — § "Entry names encode shape and type" states the `uint128` byte order with an example, and the "two byte orders" note covers a digest stored in a column, branch `fix-1208-01-digest-byte-order`._
  - Line 95 ("`.zst`: exactly one frame") vs `lib.rs:300–306`: `decode_zst_stream` decodes every frame, so the reader accepts a multi-frame `.zst` entry. Say what a reader does with one.
**Third copies:** none.
**Opening:** Passes.
**Shape / prose:** Failure 6: no finding (0 links, 0 identifier hits outside Implementations). Failure 7: 20 "do not drift into five different files that only look alike" → "do not diverge in layout"; 173 "both lean on that" → "both rely on that"; 204–205 "it is where the hashes land" → "it holds the hashes"; 153–154 "is the format's business" → "is defined by each format".
**Checked:** Container rules 7 (1 wrong). Non-goals 3 (0 stale).
**Recommendation:** update spec.
**Unclear / incorrect / suspicious:** none.
> _Status (2026-12-10): **Done** — a `.zst` entry stays exactly one zstd frame, and the readers now enforce it: every writer writes one frame and all 307 `.zst` entries of the ten checked-in archives are one frame each, while the suffix rule exists so that a decoder that stops after the first frame can read any `.zst` entry whole, so relaxing it would have undone that. The new `sfmtool_archive_io::check_one_zst_frame` refuses two frames, or a skippable frame before, after or instead of the frame, as `InvalidFormat` naming the entry; every `sfmtool-archive-io` reader runs it, and so do the `.kdf` reader and summary, which decode their `.zst` entries themselves. The container spec states the refusal and that it is no format version change, since it refuses only files no writer writes; tests in `sfmtool-archive-io` and `sfmtool-kdf-format`. The four Failure 7 phrases are rewritten as suggested, branch `fix-1208-21-format-spec-items`._

## Code without specs

| surface | user-facing? | spec |
|---|---|---|
| CLI: 33 rows in `cli.COMMANDS` plus `version` | yes | all have a `specs/cli/**/…-command.md`; no command spec lacks a command |
| `ws` group (`init`, `upgrade`, `mipmaps`); `camrig` group (`create`, `cp`, `spherical-tiles`) | yes | `ws-{init,upgrade,mipmaps}-command.md`; `camrig-command.md` covers all three |
| the eight `xform` option specs | yes | each maps to an `sfm xform` option |
| `sfmtool-progress` | library | `gui/operation-progress.md`, `python-progress.md` |
| `sfmtool-archive-io` | library | `formats/archive-io-crate.md`, `formats/archive-container.md` |
| `sfmtool-{sift,matches,sfmr,camrig,kdf}-format`, `sfmtool-sfmr-patch-format` | file formats | `formats/*-file-format.md` |
| `sfmtool-colmap` | interop | `formats/colmap-interop.md` |
| `sfmtool-core`: 141 second-level modules in `analysis bench camera features geometry patch reconstruction spatial spherical workspace` | library | 138 named in a spec by file, path or main symbol; 3 not (below) |
| `sfmtool-core` top-level `machine numeric profiling readable spatial web_export workspace` | library | version-command, `core/numeric.md`, `core/README.md`, `gui/mcp-server.md`, `core/spatial/`, web-export-command, `workspace/` |
| `sfmtool-py`: 15 submodules | Python API | `python-bindings.md` |
| Python: 16 subpackages and 15 public facade modules of `src/sfmtool/` | yes | all referenced; `compare/` mainly through `compare-command.md` |
| Python: 31 internal top-level `_*.py` | via the CLI | 30 named; `_cli_utils.py` not |
| `sfm-explorer`: 66 top-level modules | yes | 64 named in `specs/gui/`; 2 not (below) |
| `.sfm-workspace.json` marker; the mip level file's APP15 record | files on disk, each with a `version` | `workspace/workspace.md`, `core/camera/mipmaps.md`; neither is named by `formats/format-versions.md`, in scope or out |

No spec names these, by module, file or main symbol (greps of `specs/` outside `drafts/`): `crates/sfmtool-core/src/bench/read_failure.rs` (39 lines, `pub(crate)`), `geometry/polynomial.rs` (90 lines, `pub(crate)`; the cubic and quadratic roots the Lambda Twist and 7-point solvers share), `patch/relief_scene.rs` (test-only), `crates/sfm-explorer/src/texture.rs` (59 lines), `src/sfmtool/_cli_utils.py` (56 lines). All are small internal helpers and acceptable as unspecced; `texture.rs` belongs in the module table of `gui/architecture.md`.

### `crates/sfm-explorer/src/widget_name.rs`
**What it does:** `set_widget_name` gives a control that has no visible label its AccessKit name; 25 call sites. **Why it matters:** indirectly user-facing: screen readers and the MCP `get_widgets` tool read these names, and no spec states which controls get a name or how it is worded. **Recommendation:** add a note to `specs/gui/architecture.md` (the module table and one paragraph on the naming rule), or to `gui/mcp-server.md` where `get_widgets` is specified.

### `src/sfmtool/_undistort_images.py`
**What it does:** implements `sfm undistort` (699 lines): the per-image remap, the output workspace, the rewritten reconstruction. **Why it matters:** user-facing. `undistort-command.md` describes the behaviour but never names the module or `undistort_reconstruction_images`, and the module carries a `progress_callback` parameter no caller passes (carried below). **Recommendation:** add the code pointer to `specs/cli/image-processing/undistort-command.md`.

### Versioned files outside `format-versions.md`
**What it does:** the workspace marker (version 2) and the mip level record (`version: 1`) are files this tool writes and reads back, and each has its own rule for what a version change means (`workspace.md` 151–153, 207–226; `mipmaps.md` 337–340). **Why it matters:** internal-but-load-bearing. `workspace.md` argues that a new optional key needs no new marker version, which is the opposite of what `format-versions.md` and AGENTS.md say of a format; `mipmaps.md` says its file "is not a file format in the sense of the I/O-shape standard", which STANDARDS does not say. **Recommendation:** add a note to `specs/formats/format-versions.md` (and STANDARDS § "Every file format has the same I/O shape") saying whether these two are in scope. Needs a decision.

## Carried from the 2026-11-14 audit

`reports/2026-11-14-spec-audit.md` (checked at `7a7ee72`, #1245) is retired with this report. The fix rounds of 2026-12-07 and 2026-12-08 resolved its substantive findings; each item it still held without a `Done`, `Declined` or `Superseded` line was checked again against `main` at `a48df558`. The eight below still hold. All are minor, discussion-grade or waiting on a decision.

- **`src/sfmtool/web_export/` fits none of the package shapes.** _Status (2026-12-08, from 2026-11-14): **Needs decision.**_ STANDARDS § "Python names mark what is public" (lines 491–512) lists the shapes a part of the package has; `web_export/` is plain-named and defines its code in `__init__.py` (199 lines, beside `index.html` and `web-export.js`) and STANDARDS does not mention it. Change the package (a `_`-named module re-exported by `__init__.py`) or add a shape.
- **Documented exceptions.** _Status (2026-12-08, from 2026-11-14): **Open**, now triaged._ The 17 untriaged "the exception" phrases are now 35 hits, of which 8 document an exception to a rule (STANDARDS § "A convention has no documented exceptions"): `core/patch/cluster-patches.md:272` (the clusters source admits rejected members, against the spec's own consumer rule at 253); `formats/README.md:21` (`colmap-interop.md` filed under `formats/`); `gui/architecture.md:303` and `gui/viewer-3d-bench-layer.md:246` (the measurements layer's `Rgba8Unorm` target, against the linear-light rule); `gui/scene-graph.md:1663` (the photograph cache, against "every image/point-keyed cache re-keys by ref"); `gui/mcp-server.md:7768` (`set_window_layout`'s document, against the schema-against-parser walk); and, by wording only, `gui/edits/bake-transform.md:16` and `AGENTS.md:108`. For each, either the code changes to follow the rule or the rule's own scope is restated so that no exception is needed. This run adds two of the same kind: `mipmaps.md` 337–340 and `sfmtool-camera-models.md` 15–17.
- **`*Params` settings structs.** _Status (2026-12-08, from 2026-11-14): **Open**; tracked in `reports/2026-11-13-hygiene-audit.md` § "Convert the remaining `mod.rs` files and rename the settings structs"._ 27 public settings structs in `sfmtool-core` still end in `Params` or `Config` (STANDARDS § "A settings struct is named *Options"), among them `DisFlowParams` (`features/optical_flow/params.rs:15`), `ConstellationParams` (`features/kdforest/constellation.rs:73`; `ConstellationOptions` is taken by a bench struct), `ViewSelectParams`, `KeypointLocalizeParams`, `KeypointSubpixelParams`, `MemberCoherenceParams`, `CellPlaneParams`, `PiecewiseParams`, and `InfinityParams` (`analysis/infinity/discover.rs:49`, met in this run).
- **The "Spec shape" shortlist.** _Status (2026-12-08, from 2026-11-14): **Triaged**; one finding._ See mechanical check 3: `core/geometry/translation-averaging.md` fails failure 2 and four specs meet it weakly.
- **`inlier_fraction_of` is written twice, beside a public third copy** (from 2026-10-09). `crates/sfmtool-core/src/geometry/pose_verification.rs:175` and `geometry/reconstruction_growth.rs:213` each define the same private function, and `geometry/reprojection.rs:100` has the public `inlier_fraction`. Make one `pub(crate)` helper. (update code)

  > _Status (2026-12-08): **Partially done** — growth's copy is now `inlier_fraction_within` in `geometry/reconstruction_growth/steps.rs`, the unchecked function under the public `pose_inlier_fraction`, which takes the bound as an argument. `pose_verification.rs` still defines its own `inlier_fraction_of`, branch `growth-primitives`._

- **`sfm undistort` never passes `progress_callback`** (from 2026-10-09). `undistort_reconstruction_images` takes it (`src/sfmtool/_undistort_images.py:242`, called at `:351` and `:531`); `_commands/undistort.py` passes none and no other caller does. The command reports through it or the parameter goes. (update code)
- **The array-layout rule for bindings is in no spec** (from 2026-10-09). That every NumPy buffer is read through `to_contiguous!` or `.as_standard_layout()` is stated only in the doc comment on the macro in `crates/sfmtool-py/src/lib.rs` (about 40 comment lines); `python-bindings.md` does not mention either name. Add a section there and cut the comment to the contract and a link. (update spec)
- **"bearing" means two things** (from 2026-10-09, discussion-grade). GLOSSARY uses *bearing* for a point at infinity (lines 132, 526–527); `core/geometry/absolute-pose.md` uses it 21 times for an observed ray direction. Settle the word in GLOSSARY and follow it in the spec.

### Specs read by the 2026-11-14 and earlier audits

Each spec those audits read, that this run did not read again and that still exists, is kept as a heading so the `audit-specs` sampler still counts it as audited.

### specs/cli/colmap-interop/from-colmap-bin-command.md
### specs/cli/colmap-interop/to-colmap-bin-command.md
### specs/cli/image-feature/match-command.md
### specs/cli/image-feature/sift-command.md
### specs/cli/image-processing/flow-command.md
### specs/cli/image-processing/undistort-command.md
### specs/cli/reconstruction/inspect-command.md
### specs/cli/reconstruction/motion-command.md
### specs/cli/reconstruction/solve-command.md
### specs/cli/reconstruction/xform/localize-keypoints-command.md
### specs/cli/reconstruction/xform/refine-normals-command.md
### specs/core/analysis/cluster-census.md
### specs/core/bench/editable-track.md
### specs/core/bench/nearby-sources.md
### specs/core/bench/nearby-tracks.md
### specs/core/bench/pairwise-flow-normal.md
### specs/core/bench/pairwise-flow-normal-measurements.md
### specs/core/bench/track-at-pixel.md
### specs/core/camera/epipolar-curves.md
### specs/core/camera/hdr-to-srgb.md
### specs/core/camera/image-warping.md
### specs/core/camera/ray-grid-projection.md
### specs/core/camera/reading-and-writing-images.md
### specs/core/camera/refit-camera-intrinsics.md
### specs/core/camera/sfmtool-pinhole-kernels.md
### specs/core/features/cluster-covisibility.md
### specs/core/features/cluster-selection.md
### specs/core/features/covisibility-selection.md
### specs/core/features/descriptor-matching.md
### specs/core/features/flow-based-matching.md
### specs/core/features/gpu-optical-flow.md
### specs/core/features/kdf-constellation-query.md
### specs/core/features/kdf-layout-measurements.md
### specs/core/features/lazy-kdforest-query.md
### specs/core/features/optical-flow.md
### specs/core/features/randomized-kdtree-forest.md
### specs/core/features/sift.md
### specs/core/features/track-cluster-matching.md
### specs/core/geometry/absolute-pose.md
### specs/core/geometry/affine-factorization.md
### specs/core/geometry/baseline-direction.md
### specs/core/geometry/bundle-adjustment.md
### specs/core/geometry/estimate-intrinsics.md
### specs/core/geometry/focal-vote.md
### specs/core/geometry/pose-verification.md
### specs/core/geometry/relative-pose.md
### specs/core/geometry/reprojection-residuals.md
### specs/core/geometry/rotation-init.md
### specs/core/geometry/rotation-locked-resection.md
### specs/core/patch/blur-matched-zncc.md
### specs/core/patch/candidate-track-spawning.md
### specs/core/patch/cell-plane-normals.md
### specs/core/patch/cluster-patch-refinement.md
### specs/core/patch/reference-view.md
### specs/core/patch/zncc-self-similarity-radius.md
### specs/gui/camera-intrinsics.md
### specs/gui/mcp-server.md
### specs/gui/panel-layout.md
### specs/gui/track-view.md
### specs/gui/viewport-navigation.md
### specs/python-bindings.md
### specs/STANDARDS.md

## Dropped for lack of evidence

Suspected by a reader and not shown with a line that was read, so not reported as findings:

- `explorer-call`: whether the viewer answers a JSON-RPC error with HTTP 200 (exit status 3) or a 4xx (which would give 4); the `rmcp` source was not read.
- `camera-model-registry`: whether `EQUIRECTANGULAR`'s absence from the Python name tables causes a failure a user can meet; not traced.
- `fill-surface-gaps`: a panic through `observation_offsets[p + 1]` (`sites.rs:203`) when Rust code writes inconsistent `point_set` fields directly; whether a check covers it was not confirmed.
- `find-points-at-infinity`: whether a NaN `eps_deg` makes the k-d tree's radius query panic; the library's behaviour was not read.
- `interaction-rules`: that a long right press with no motion on the Image Browser's minibar selects an image (it rests on an egui rule not opened), and whether Track View's row menu should unpin a whole multi-selection (G3 does not address it).
- `sfmr-file-format`: `sfmtool-pinhole-kernels.md:510` says "the projection methods panic on non-zero rates on any model but this one", a possible caller-input panic; the projection code was not read.
- `matches-file-format`: whether a deflate (non-STORE) entry is refused.
- `photograph-cache` / `view-region-pyramids`: whether `TiledPhotograph::from_image` can run over a second on a 200-megapixel image with no cancel poll; not measured.
- `measurement-view`: `measurements/fixture.rs:19–23` gives two rows distances that look inconsistent (1.5 m and 3.0 m); the geometry was not checked.

Kept in the sections but marked unconfirmed there, because they were read from the code and not run: the `K = 0` probe in `mipmap/check.rs:124`, the right press that zooms before the menu opens (`viewer_3d/input.rs`), and `verify_matches` passing a file `read_matches` refuses.

## Top priorities

1. **Format readers and verifiers that do not enforce the rules their specs state** (update code; STANDARDS § "Every file format has the same I/O shape", each format validated in its format crate). `verify_sift` checks no array's decoded length against its entry name (`sfmtool-sift-format/src/verify.rs:49,83–96`), and the `.sift` readers apply no content check, so a file with no `image_to_gray` reads. `verify_matches` only hashes four counts and names that `read_matches` refuses (`verify.rs:332–338` vs `read.rs:198–309,563`). The `.kdf` reader checks the version after the typed parse (`read.rs:1343–1355`), unlike camrig and sift, and an undecodable frame has two verifier outcomes. The `.sfmr` reader and verifier disagree on `has_keypoints_xy: false` in an `embedded_patches` file, and a second entry of a known stem is outside every hash and unreported; `.matches` has no stray-entry rule at all. Decide the two stray-entry questions first.
   > _Status (2026-12-09): **Partially done** — the `.sift` part is done (verifier length checks, readers apply the content checks), branch `fix-1208-02-sift-verify-content`; the `.matches`, `.kdf` and `.sfmr` parts are open._
   >
   > _Status (2026-12-09): `.matches` part **Done** — the verifier reports the four rules the reader refuses, and `.matches` has the `.sfmr` stray-entry rule, branch `fix-1208-03-matches-verify-rules`._
   >
   > _Status (2026-12-09): the `.kdf` part is **Done** — version read before the typed parse, one `Io` outcome for an undecodable frame, branch `fix-1208-04-kdf-version-first`._
   >
   > _Status (2026-12-09): **Partially done** — the `.sfmr` reader now refuses `has_keypoints_xy: false` in an `embedded_patches` file, as the verifier does, branch `fix-1208-05-sfmr-stray-and-embedded-flags`; a second entry of a known stem: **Needs decision** (see § `specs/formats/sfmr-file-format.md`)._
2. **The digest columns' byte order is documented wrongly in four format specs** (update spec). `matches-file-format.md:395,401`, `sfmr-file-format.md:1308,1319,1331`, `kdf-file-format.md:228–229` and `archive-container.md:136–153` say a `uint128` hash column is little-endian; the code and the checked-in files store each digest most significant byte first (`sfmtool-archive-io/src/lib.rs:848–856`). A second implementation following the specs writes reversed hashes. This is the one place found where a format spec would produce a non-conforming file.
   > _Status (2026-12-09): **Done** — `archive-container.md` § "Entry names encode shape and type" now states that a `uint128` element is the digest's 16 bytes most significant first, XXH128's canonical form, and the "two byte orders" note covers a stored digest; `matches-file-format.md`, `sfmr-file-format.md` and `kdf-file-format.md` link to it, the `.kdf` spec's two container summaries no longer call every binary array little-endian, the `.kdf` image-table doc comments and a `_patch_compaction.py` docstring say the same, and `test_a_digest_column_stores_each_digest_most_significant_byte_first` checks the checked-in seoul_bull ground truth's `image_file_hashes` against `xxhash` digests, branch `fix-1208-01-digest-byte-order`._
3. **Caller input that panics or fails without a message** (update code; STANDARDS § "Caller input never panics"). Nine public batch triangulation and point-or-bearing functions `assert_eq!` or index on caller lengths and offsets (`reconstruction/triangulation.rs:133,246–271`, `triangulation/point_or_bearing.rs:226,376–411`; a fix is in progress on `fix-1207b-36-analysis-batch-input-checks`); `find_infinity_tracks` does the same (`analysis/infinity/discover.rs:131–137`); a version 2 workspace marker with no `feature_prefix_dir` passes `load_workspace_config` and then raises a bare `KeyError` in `sfm sift`, `sfm solve` and `sfm pick-images`; `explorer_call.py:448,497` raises `KeyError` on an unexpected reply. Two more need a reproduction first: `sfm ws mipmaps --check` reporting a 1-pixel-thin out-of-core photograph missing (`mipmap/check.rs:124`), and a right press that zooms the 3D view before its menu opens (G3).
   > _Status (2026-12-09): **Partially done** — the workspace part is done: `load_workspace_config` refuses a version 2 marker with no string `feature_prefix_dir`, naming the file and the field, branch `fix-1208-07-workspace-marker-checks`; the triangulation, `find_infinity_tracks`, `explorer_call.py` and the two items needing a reproduction are open._
   >
   > _Status (2026-12-09): **Partially done** — `find_infinity_tracks` returns `InfinityInputError` for a slice of another length and for parameters out of range, branch `fix-1208-08-find-infinity-tracks-input`; the other items are open._
4. **Spec text a reader would act on and get wrong** (update spec; each has a clear right side). `explorer-call-command.md:147` names a `screenshot` argument `include_widgets` that does not exist (it is `widgets`), and its `--field` example, also in `--help`, names a field `get_point` does not return. `workspace.md`'s session examples run `sfm ws init --dsp`, which is a `UsageError`; its marker example does not hash to its own `feature_prefix_dir`; it gives the current `.sfmr` version as 16 (it is 18). `sfmr-file-format.md:2747–2752` shows a `tracks/metadata.json` the reader refuses. `measurement-view.md:886–904` still describes the old G3, its interface block predates three signature changes, and it says no checked-in file has measurements (seattle_backyard's has three). `track-table.md` calls the panel the tenth of eleven. `select-points-command.md` presents `per_image=10` as valid without `min_per_image`, and it fails. `lazy-kdforest-query.md:514–515` gives the cost of the 2 KiB default as 2.8% where its own table gives 1.6–2.4%.
   > _Status (2026-12-09): **Partially done** — the `measurement-view.md` part is done (the old G3, the interface block, the checked-in measurements), branch `fix-1208-10-measurement-view-spec`; the other specs named here are open._
5. **Second copies that have started to disagree** (prefer removing the copy to re-syncing it). Thirteen sentences in `specs/gui/` restate G3 beside its citation and four restate G4; the G3 change had to edit each and missed one. The median and quantile rule is written four times and the workspace resolution rule four times. About 650 lines of doc comments in the sampled code re-derive their specs, and at least six of them are now wrong where the spec is right (`photograph_cache.rs:1573`, `photograph_cache/tiles.rs:518`, `sfm-explorer/src/state.rs:773–790`, `registry.rs:43`, `spherical/tile_rig.rs:176–180`, `sfmtool-py/src/lib.rs:25–27`). `src/sfmtool/camera/cameras.py` keeps a hand-written copy of the camera registry's parameter names that no test compares. Ten anchors are broken because `tests/test_spec_links.py` does not check fragments; extending it is the mechanical tie that keeps them fixed.
   > _Status (2026-12-09): **Partially done** — the `spherical/tile_rig.rs:176–180` doc comment now states the coverage angle times `overlap_factor` and points at the spec, whose `overlap_factor` row and `new` doc block now say the same, branch `fix-1208-06-camrig-attributes-object`; the other five comments and the rest of the item are open._
