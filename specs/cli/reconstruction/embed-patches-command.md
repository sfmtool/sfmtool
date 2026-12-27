# `sfm embed-patches` Command

## Overview

`sfm embed-patches` makes photometric patch matching, in place of SIFT
descriptor matching, decide a reconstruction's tracks and keypoints. Its input
is a `sift_files` `.sfmr`, typically straight from `sfm solve`, whose
observations are SIFT detections joined into tracks by descriptor matching. The
command gives each point a small oriented patch, renders the patch in every
image that geometrically sees the point, and compares the renders by ZNCC to
decide both which images belong to the point's track and where in each image
the point lies. An image that SIFT matching missed joins the track when its
render agrees with the others, an observation whose render does not agree is
dropped, and each kept keypoint is placed by aligning its render to the
render of the point's reference observation rather than copied from the SIFT
detection. The point and
observation counts therefore usually differ from the input. The output is a new
`embedded_patches` `.sfmr`, in which each point carries its patch and an image
of its appearance and each observation carries its keypoint inline. The `.sift`
files are read in one step, which sizes each patch from the SIFT feature scale,
seeds the keypoints at the SIFT detections and reads the image hashes, so they
must be present for the run; the input file is never modified.

The conversion:

1. **Build a patch frame.** A keypoint anchors the point's surfel, so each point
   needs a `(u, v)` frame. The command initializes each frame (normal from the
   mean viewing direction, via `to_embedded_patches`) and turns it to its
   grown-plane normal (the op `refine_all_normals`; see Behaviour Notes).
2. **Derive the keypoints over expanded, vetted patch views.** For each point,
   expand the track with the other views that geometrically see the surfel,
   photometrically vet them against a track-seeded template, and align each
   view's keypoint to the point's reference render: the tile of its reference
   observation, which the reference-view rule picks from the views' renders at
   their starting keypoints, and whose keypoint is not moved. The discrete
   keypoint localizer places each view, and the sub-pixel refiner then refines
   it against the same reference.
3. **Write an `embedded_patches` file.** Drop the `.sift`-link columns, add the
   inline keypoints, pin image identity directly, and compact — so the result
   verifies and loads with no `.sift` present.

This is a Reconstruction-category command (`src/sfmtool/_commands/`).

## Command Syntax

```bash
sfm embed-patches INPUT.sfmr [OUTPUT.sfmr] [options]
```

`INPUT.sfmr` is a `sift_files` reconstruction (e.g. straight from `sfm solve`).
The command builds a patch frame for each point (initialize + refine its normal).
The result is written as an `embedded_patches` file.
When `OUTPUT.sfmr` is omitted it is written next to the input as
`<stem>-embedded.sfmr`; if that name is taken, a numeric suffix is appended
starting at 2 (`<stem>-embedded-2.sfmr`, `-3`, …), mirroring `sfm xform`. The
input is never overwritten — writing over it requires passing its path explicitly
as `OUTPUT`.

## Options

| Option | Type | Default | Description |
|---|---|---|---|
| `--min-relative-zncc` | float | 0.7 | Minimum ZNCC a view must reach, as a fraction of its peers' — used both to admit candidate views (against the track-seeded template) and, when the views are aligned to the reference render, to drop a view whose blur-matched score against it is below this fraction of the median over the views other than the reference. |
| `--min-absolute-zncc` | float | `0.5` | Discard an **observation** whose blur-matched score against the point's reference render is below this absolute floor, however few views the point has left. On a two-view point the relative bar compares the one view's score with itself and always passes, so this floor is what refuses a pair of unrelated surfaces, and a point it leaves below `--min-views` is dropped whole. `0` disables it. |
| `--max-member-zncc-self-similarity-radius` | float | `2.5` | Discard an **observation** whose own patch tile fixes no 2D position: its [ZNCC self-similarity radius](../../core/patch/zncc-self-similarity-radius.md), how far the tile can slide over itself and still match itself, is above this, in **patch-grid** pixels. Applied to one view's tile before it is scored against anything, so a flat sky or water crop, or a lone straight edge, is not aligned at all. The radius reads at most `3`, so `3` or more turns nothing out. `0` disables it. The default is `2.5`, the bench's bar; see [the member gate's default](../../core/patch/patch-keypoint-localization.md#the-member-gates-default). |
| `--search` | float | 6 | The reach of each view's search around its starting keypoint, in **patch-grid** pixels. |
| `--max-shift-px` | float | 3.0 | Discard an **observation** whose keypoint sits more than this from the point's projection, in **source-image** pixels (an absolute distance, not the move from the seed). |
| `--min-views` | int | 2 | Drop a point left with fewer surviving observations after discards. |
| `--patch-size` | float | `15.0` | Surfel size — the full patch edge length (in feature-size multiples) used to render the patch. Halved to the library half-extent and passed to `to_embedded_patches` (`extent="feature_size"`), the step that builds the frame. The default is the size `sfm xform --to-embedded-patches` and the viewer's conversion use. Smaller patches give the normal and keypoint refiners less texture (weaker normals, more self-similarity culls); larger ones keep fewer observations. See [why the patch size defaults to 15](#why-the-patch-size-defaults-to-15). |
| `--subpixel` / `--no-subpixel` | flag | on | Run the photometric sub-pixel keypoint refinement (LK / ECC Gauss–Newton against the point's reference render, one pass) once per round. `--no-subpixel` moves no keypoint: the localizer's keypoints are used as they are, and the final round still runs the stage render-only to render each point's stored bitmap and validity at those keypoints. See [`specs/core/patch/keypoint-subpixel-refinement.md`](../../core/patch/keypoint-subpixel-refinement.md). |
| `--rounds` | int ≥ 1 | `2` | Number of (normal-refinement, keypoint-refinement) rounds, alternating the two. Round 1 fits the grown-plane normal at the SIFT keypoints, then runs the discrete localizer (the seed) and the sub-pixel keypoint refine; each subsequent round fits every normal again at the previous round's keypoints, over the point's current views, then re-refines the keypoints against the new normals — a fixed-point alternation. The default `2` runs one refinement pass on top of the seed round (most of the normal/keypoint convergence gain lands in the first extra round); raise it for the tail. The per-point patch views (membership) are fixed after round 1 (and per-round grazing drops only shrink them). With a `progress` sink (the CLI wires `click.echo`) each round prints its mean normal change (deg) and mean keypoint shift (px). |
| `--max-obliquity-deg` | float 0–90 | `80` | In every round, after the normal refinement and before the sub-pixel keypoint refinement, drop every observation viewing its surfel more than this many degrees off the refined normal (`\|v̂·n\| < cos θ`), the reference observation included; the sub-pixel pass's reference-view rule then picks a new reference from the views left, and the output records it. A grazing view renders as a **degenerate smear** that erases surface texture, which biases the keypoint fits against it and the next round's normal. Dropping those views keeps the round alternation on the well-observed, near-frontal views. `90` disables the filter. The obliquity is exactly the `inspect --strips` magenta-dot radius (`sin θ`). |
| `--max-zncc-self-similarity-radius` | float ≥ 0 | `2.5` | Drop a **point** whose round-1 stored bitmap (the render the sub-pixel stage makes after round 1) fixes no 2D position: its [ZNCC self-similarity radius](../../core/patch/zncc-self-similarity-radius.md), how far the bitmap can slide over itself and still match itself, is above this, in **patch-grid** pixels. Read right after round 1's sub-pixel refine, before the multi-round refinement, so the points it drops cost nothing further. It is read [the overlap way](../../core/patch/zncc-self-similarity-radius.md#the-overlap-reading), as the member gates read their tiles: each shift is correlated over the samples the bitmap holds, with alpha above 0, on both sides. It drops points on a straight edge or a flat patch, which the agreement gates let through. A point with no bitmap has no reading and is left to the track thresholds. The radius reads at most `3`, so `3` or more turns nothing out; `0` disables it and skips the round-1 bitmap render on a multi-round run. The default is `2.5`, the member gate's bar. |
| `--localize-search-strategy` | choice | `exhaustive` | How the keypoint localizer searches each view's shift window for the best match to the reference render. `exhaustive` (default) scores the full `(2·margin+1)²` grid via the SIMD SAXPY accumulator and takes the highest peak. `plus_descent` is steepest ascent on the 4 axis neighbours from the starting keypoint, scoring about a dozen cells per view via an AVX2 gather kernel; it stops at the peak nearest the start, which from a start 2 px or more off is often a side peak. The measurements, accuracy and time, are in [`patch-keypoint-localization.md`](../../core/patch/patch-keypoint-localization.md#how-the-alignment-was-measured). See [`specs/core/patch/keypoint-localization-search-cache.md`](../../core/patch/keypoint-localization-search-cache.md). |
| `--sampler` | choice | `per_view` | Pyramid sampler for the photometric kernels of the pipeline (view selection, keypoint localization, sub-pixel refinement, the stored bitmap's render and the observation readings; the grown-plane normal step works at the same grid resolution but renders with its own sampler, so it does not take `--sampler`): `per_view` applies the sampler rule to each view, rendering it with `anisotropic` where `bilinear_mip` would read its less compressed axis at least 1.5× too coarsely and with `bilinear_mip` otherwise, so every kernel reads the same view through the same sampler (see [`specs/core/camera/image-warping.md`](../../core/camera/image-warping.md) § "Choosing the sampler per view"). The other three render every view with one sampler: `bilinear_mip` taps the mip level nearest the warp's compression, bounding aliasing on cross-scale views at ~bilinear cost; `anisotropic` also resolves oblique footprints, with the AVX2 kernel at 0.65–1.55× the cost of `bilinear_mip` per tile (the most on views compressed 10 times or more along one axis) and 1.8–4× it on a CPU without AVX2 (the value+gradient render the sub-pixel refinement reads has no AVX2 kernel and costs 2.8–7×); `bilinear` taps the full-resolution level only. |

The two `--search` / `--max-shift-px` budgets are in different units on purpose:
`--search` bounds the alignment in the patch's own grid (the localizer's
search), while the discard gate `--max-shift-px` is read back in
source-image pixels (the pipeline's quality control). See the core specs.

**Failures are discarded, not back-filled** — every keypoint written reflects a
real registration (see Behaviour Notes), so the output observation set is the
input track reshaped (expanded by vetting, trimmed by drops), not copied through.

## Behaviour Notes

- **Photographs.** The command reads the photographs
  `workspace_dir / image_name` with `ImagePyramidSet.read(recon, cache=…)`
  ([patch-cloud.md](../../core/patch/patch-cloud.md#cameraviews)) through one
  `PhotographCache` it makes with the default budgets, and every kernel call
  of the run reads that one set. It reads them as the viewer reads them: the
  set holds no pixel, and the cache keeps the photographs' tiles under its
  budget, decoding an in-core photograph again for a tile it has evicted. A
  photograph out of core, one in a workspace with a side over 1536 px and no
  side of 1 px, is read from its mipmap, which is made first when it is
  missing or stale ([mipmaps.md](../../core/camera/mipmaps.md)). In core the
  pixels are those of `sfmtool.fileio.read_image_rgb`, so the command writes
  the file it wrote when it decoded every photograph whole, byte for byte.
  After the pipeline it prints the cache's whole decodes, mipmaps made and
  budget, and, when it decoded the in-core photographs more times than there
  are of them, the line saying so, both as
  [`sfm cluster-patches`](../image-feature/cluster-patches-command.md#process)
  prints them (`Photographs: 17 whole decodes, 0 mipmaps made, cache budget
  15.9 GiB`).
- **Normal step.** Each round turns every finite point's patch to its
  grown-plane normal: the op `refine_all_normals`, through `sfmtool.ops.run`, with
  `normal` the op `grown_plane_normal` at the patch resolution
  `R` the other kernels run at (24 from this command, which has no option for
  it; the Python function `embed_patches` takes it as `resolution`), its other
  settings at their defaults. The value it reads stores no patch
  bitmaps, so its working grid's side follows the reference view's footprint
  within `R` to `2R`, and the render and reading it ends with are at `R`. The
  step does for each point what Track View's *Grown Plane Normal* does to a
  track put on the bench from it with every observation `in`
  ([refine-normals.md](../../core/bench/refine-normals.md)). The plane is
  fitted over the point's track at the keypoints the round starts from: in
  round 1 the SIFT detections, and in later rounds the previous round's
  keypoints over the views the localizer kept, the views the vetting added
  included, since the compaction between rounds writes them as the point's
  track. No keypoint moves. A point at infinity, a point the step leaves
  unchanged (no view joined, or a large turn on weak evidence) and a point it
  refuses (fewer than two observations, among others) keep their frames. Only
  the turned frames are carried on: the reference, the bitmap, the colour and
  the readings the output stores are chosen and written by the later steps, as
  below. Each round's normal step notes how many normals it turned and their
  mean agreement, which the command prints after the step's time. The photometric normal search's options
  (`--obliquity-weight-power`, `--fronto-prior-weight`, `--refine-max-views`)
  are not options of this command. The grown plane was compared with the
  photometric search it replaced on the seoul_bull and kerry_park ground
  truths in
  [embed-patches-normal-rounds-amendment.md](../../drafts/embed-patches-normal-rounds-amendment.md#measurement-2026-10-30):
  lower median normal error on both, a higher mean, about one percentage
  point fewer observations passing the `0.70` blur-matched bar, and three to
  five times the run time, most of it in round 2's normal step. Every round
  runs the normal step; running it in one round only is proposed in that
  draft.
- **Patch views.** Each point is localized over its track **plus** the other views
  that geometrically see the surfel and pass photometric vetting (based on
  `--min-relative-zncc`).
- **Alignment to the reference render.** Each point's views are aligned, in one
  pass, to its reference render: the `R×R` tile of its reference observation at
  that observation's starting keypoint. The reference is the reference-view
  rule's pick from the views' renders at their starting keypoints; where the
  rule finds no eligible view, there is no template and no view is the
  reference, and every view keeps its starting keypoint. An observed view starts at its stored (SIFT) keypoint,
  and a view the vetting added starts at the point's projection. The
  reference's keypoint is not moved. Every other view is searched once within
  `±--search` patch-grid px of its start, and the sub-pixel refiner then
  refines it against the same reference render in each round; later rounds keep
  the reference. The obliquity cut (`--max-obliquity-deg`) runs before each
  round's sub-pixel pass and drops a reference like any other view; the pass's
  reference-view rule then picks a new one from the views left, and that is the
  reference the output records. Round 1's sub-pixel pass therefore sees only
  the views the cut keeps, so the round-1 bitmaps the early self-similarity
  cull reads (below) are rendered from that set: a point whose reference the
  cut drops is read from its new reference's tile. With `--max-obliquity-deg`
  below `90`, the set of points
  that cull removes can differ slightly from a run that cut after round 1's
  sub-pixel pass.
- **Observation thresholds.** A view is dropped if it can't be localized
  cleanly (grazing view, out-of-frame keypoint), if its own tile pins no 2D
  position (its ZNCC self-similarity radius above
  `--max-member-zncc-self-similarity-radius`, when that gate is on), if its
  keypoint sits more than `--max-shift-px` from the point's projection, if its
  blur-matched score against the reference render, read where the alignment
  put it, is below `--min-absolute-zncc`, or if that
  score falls below `--min-relative-zncc` of the median over the views other
  than the reference. The reference faces none of these gates after the
  grazing check, and a point can come out of localization below `--min-views`
  and be dropped whole.
- **Reference bitmaps.** Each surviving point's stored bitmap is the tile of
  its **reference observation**, the one its views were aligned to, at the
  final per-view keypoints of the sub-pixel keypoint-refinement stage
  (`refine_keypoints(render_bitmaps=True)`; with `--no-subpixel` the stage
  still runs render-only at the localizer's keypoints), and
  `tracks/reference_observations` records which observation it is
  ([reference-view.md](../../core/patch/reference-view.md) § "The stored
  bitmap"). Where the views were aligned to nothing, because the rule finds no
  eligible view, the point gets no bitmap and is dropped (below). Points at
  infinity go through the same
  `w`-aware render path and get a real bitmap — no zero-row exemption. An
  input that is already `embedded_patches` and stores reference observations
  keeps them wherever the views are aligned to them: each round's kernels are
  given the stored reference, and the compaction records the reference the
  views were aligned to as the observation of that image in the point's final
  track (`compact_to_embedded_patches`). So a point takes the rule's pick only
  where it stores `-1`, where its reference left the patch views (the obliquity
  cut, or the localizer's grazing pre-filter), or where its reference's core
  does not render at its keypoint, so nothing could be aligned to it. The
  bitmap and the recorded reference therefore always name the same
  observation, and no bitmap that is one view's render is recorded under
  `-1`. With the sub-pixel pass on, the keypoints name it too. With
  `--no-subpixel` and `--rounds` 2 or more, a point whose round-1 reference
  the obliquity cut drops keeps the keypoints the localizer aligned to that
  reference, since no pass moves them again, and the final render-only pass
  records the rule's pick over the views left. Every point with a reference, kept or picked, then has its bitmap
  rendered again from that observation through the compacted value's stored
  `f32` keypoints and frame (`render_from_references`), so dropping and adding
  the bitmaps later gives the same bytes.
- **Observation readings.** Once the bitmaps and the references are final,
  every observation of the output is rendered again at its stored keypoint, as
  the bitmaps are, and read for the
  [observation readings](../../formats/sfmr-file-format.md#observation-readings-optional)
  the file then stores: its ZNCC self-similarity ellipse, the viewing angle,
  tilt and zoom of its render, and its plain and blur-matched scores against the
  point's stored bitmap, `1` for the reference observation
  (`with_observation_readings`, `PatchCloud.read_observations`). The rows are
  read on the stored `f32` keypoints and frames, so reading the file again
  gives the same rows. The rounds before the last write none: their tiles are
  rendered at keypoints and against bitmaps the output does not keep. On the
  dino_dog_toy solve (17,905 points, 262,430 observations at `R = 24`) the
  reading took 1.8 s of a 52 s run.
- **Self-similarity cull.** After round 1 the sub-pixel stage renders each
  point's bitmap (whatever the round count, while the cull is on),
  and a point whose bitmap's ZNCC self-similarity radius is over
  `--max-zncc-self-similarity-radius` is dropped before round 2. The reading
  depends on the point's own bitmap alone, so dropping a point early changes
  no other point's bitmap. On the seoul_bull and kerry_park solves, measured on fused-mean bitmaps
  before the stored bitmap was the reference view's render, it dropped 59
  of 837 and 292 of 1,886 points at the default. The run records the bar
  in the file's `tool_options` as `max_zncc_self_similarity_radius`; files
  written before the cull read the radius carry `max_keypoint_uncertainty` there, and
  nothing reads either key back.
- **Sampler.** The run records `--sampler` in `tool_options` as `sampler`, and
  beside it `anisotropic_threshold`, the sampler rule's threshold the renders
  were made under (`1.5`), or null for a fixed sampler. With the threshold and a
  view's zoom a reader can work out which sampler rendered it.
- **Track thresholds.** A point is dropped whole when its support count falls
  below `--min-views`, or when the sub-pixel stage produced **no valid
  bitmap** for it (fewer than two views, or no reference view because the
  reference-view rule finds no eligible view) —
  the same rule for finite and infinity points, so no kept point carries an
  all-black bitmap.
- **Image identity.** For each surviving image, `images/image_file_hashes[i]` is
  copied from the image's `.sift` `image_file_xxh128` metadata field (hex → 16
  bytes, the same decode already used for `sift_content_hashes`).
- **Point errors.** Every compaction, the final one and those between rounds,
  computes each point's RMS reprojection error again on the keypoints it
  writes (`compact_to_embedded_patches` calls `recompute_point_errors`). The
  input's errors are not carried over: the vetting and the sub-pixel rounds
  change the tracks and move the keypoints, so they were measured on other
  observations; on the 85-image dino_dog_toy solve the observation count grows
  from 72,936 to about 162,000, and one point's input error of 1.51 px is
  10.33 px on its written keypoints.

## Why the patch size defaults to 15

`--patch-size` defaults to 15 feature sizes edge to edge, the same size
`sfm xform --to-embedded-patches` (`extent_value=15`), the
`to_embedded_patches` binding (`extent_value=7.5`, a half-extent) and the SfM
Explorer's `Convert to Embedded Patches` use, so every route from a
`sift_files` reconstruction gives a patch of one size.

The size comes from a blind review of grown-plane normals. One reviewer judged
40 points drawn unselected from fresh solves of the four test-data datasets, 10
from each, with the patches made by `sfm xform --to-embedded-patches` at a full
edge of 5. Asked what size each patch should be, the reviewer wanted 23 of the
38 patches that could be judged larger: 12 about twice as large, 5 about three
times, 6 four times or more. The grown-plane normal fitted at each size was
accepted on 14 of 40 points at an edge of 5, at least 17 at 10, 23 at 15, 19 at
20 and 17 at 30. Differences of two or three points are within chance on one
reviewer and 40 points, and no per-point reading tested chose a size better
than a constant 15.

An earlier sweep of `--patch-size` on one capture found 11 best, with the
observation count falling as the patch grows past 7: about 5% fewer observations
at 15 than at 11, and 11% fewer than at 7, because the grazing cull scales with the patch extent. On the four
test-data datasets, each solved as its `scripts/init_dataset_*.sh` does, 15
keeps more observations than 11 rather than fewer:

| Dataset | Points out at 11 / 15 | Observations out at 11 / 15 | Median point error at 11 / 15 |
|---|---|---|---|
| seoul_bull (983 points in) | 802 / 830 | 3,903 / 4,086 (+4.7%) | 0.60 / 0.64 px |
| seattle_backyard (3,258 in) | 3,217 / 3,199 | 31,938 / 31,984 (+0.1%) | 0.50 / 0.52 px |
| dino_dog_toy (18,386 in) | 17,633 / 17,686 | 292,052 / 310,811 (+6.4%) | 1.43 / 1.48 px |
| kerry_park (394 in) | 363 / 379 | 3,490 / 3,755 (+7.6%) | 0.73 / 0.77 px |

The larger patch is culled less often as self-similar (6, 1, 64 and 7 points
at 11; 1, 1, 47 and 3 at 15), and its median point error is 3% to 7% higher.
The run times were within 2% of each other on seoul_bull and dino_dog_toy, 14 s
at 11 against 10 s at 15 on kerry_park, and 84 s against 135 s on
seattle_backyard, all on a machine shared with other work. The trade-off the
sweep measured, fewer observations for a larger patch, may still hold on other
captures; the review is the reason for the default.

## Errors

- Input is already `embedded_patches` → error (nothing to convert).
- A referenced image has no resolvable `.sift` (needed for `image_file_hashes`)
  → error naming the image.
- An image's `.sift` is not
  [the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only)
  → error naming the file.

## Output

An `embedded_patches` `.sfmr` that loads and verifies with no
`.sift` companion. Its observation set is the input track reshaped (expanded by
vetting, filtered by discards, compacted), so point and observation counts
generally differ from the input.

## Usage Examples

```bash
# Straight from a solve: builds the patch frame, then writes the result next to
# the input as solve-embedded.sfmr (no output arg).
sfm embed-patches solve.sfmr

# Explicit output, tighter budgets.
sfm embed-patches solve.sfmr out.sfmr \
  --search 4 --min-relative-zncc 0.75
```

## Module Layout

The command lives in [embed_patches.py](../../../src/sfmtool/_commands/embed_patches.py)
and its orchestration in [_embed_patches.py](../../../src/sfmtool/_embed_patches.py),
which drives the Rust patch kernels through the `sfmtool._sfmtool` bindings.

- `src/sfmtool/_commands/embed_patches.py` — the Click command (argument
  parsing, validation, default-output derivation, the photographs' read
  through `ImagePyramidSet.read`, write-out); the lines it prints of the
  photograph cache are `photograph_cache_lines` in
  [_photograph_cache_report.py](../../../src/sfmtool/_photograph_cache_report.py),
  shared with `sfm cluster-patches`, `sfm xform` and the strips of
  `sfm compare` and `sfm inspect`.
- `src/sfmtool/_embed_patches.py::embed_patches` — the orchestration: a single
  `SfmrReconstruction.to_embedded_patches` bridge (the only `.sift` read) followed
  by each round's normal step (the op `refine_all_normals`), the Rust patch
  kernels exposed on `PatchCloud`, run over the embedded recon
  (`select_views` → `localize_keypoints` → `refine_keypoints`), and the
  `compact_to_embedded_patches` write tail. The kernels' cloud is the patch
  frames of the normal step's output (`.patches`), and the image hashes are
  `recon.image_file_hashes`, set by the bridge — no second `.sift` read. See the [pipeline
  spec](../../core/patch/sift-to-patch-reconstruction.md) for where the hot loops live in
  `sfmtool-core`.
- `src/sfmtool/_patch_compaction.py` — the write/compaction tail
  (`compact_to_embedded_patches`, shared with the `xform localize-keypoints` op)
  plus the `image_file_hashes_from_images` identity-hash helper, which hashes
  the image bytes (the orchestration itself sources hashes from the embedded
  recon, not this).
- `src/sfmtool/_progress.py` — `_StageEcho`, the `on_event` handler of the
  `sfmtool.progress.Progress` the command passes `embed_patches`
  ([python-progress.md](../../python-progress.md)). `embed_patches` runs each
  stage in a phase of that `Progress`, named as the command prints it
  (`round 1/2: selecting views (280 pts)`), passes the phase to the stage's
  binding, and reports each round's summary, its grazing drop and the
  self-similarity cull as info messages. The handler prints a stage's name
  and `...` as it starts, `    ...done (1.2s)` and its note when it ends (nothing when it ends by an
  exception),
  each message, and, every 5 s while the stage runs, the newest count of the
  first unit the stage's binding counts (`patches` for view selection, the
  localizer and the sub-pixel refinement, `points` for the normal
  refinement) as `    50/280 patches (17%)`. With an `on_event` handler each
  of those bindings runs on a thread of its own, so Ctrl-C stops the run
  within about 50 ms.

## Non-goals

- **A normal from the patch's pieces.** Each round's normal step is the
  grown plane; the command does not fit the depths of the patch's
  pieces and take the plane through them.
- **Two patch resolutions.** Every round renders every patch at one grid
  resolution `R`; no round runs on a coarse grid and then moves the patches
  that can support it to a finer one. A coarse and a fine tier over the same
  half-extent are proposed in [two-tier-patch-density.md](../../drafts/two-tier-patch-density.md).

## Open questions

- The discard gates (`--min-relative-zncc`, `--max-shift-px`) want tuning across
  the datasets before the defaults are fixed.
- v1 always (re)builds the patch frame for simplicity; should reusing an
  already-present frame (skipping the rebuild) be offered later as an
  optimization?
