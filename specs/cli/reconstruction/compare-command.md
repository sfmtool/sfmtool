# `sfm compare` Command

## Overview

Compares two `.sfmr` reconstructions, reporting differences in alignment, camera intrinsics,
image poses, and feature usage.

## Command Syntax

```bash
sfm compare <RECONSTRUCTION1> <RECONSTRUCTION2>
             [--by-coordinate | --by-feature-index] [--pixel-threshold PX]
             [--fragments] [--fragment-pos-threshold PCT]
             [--fragment-rot-threshold DEG] [--fragment-min-size N]
             [--strips PATH [--strips-* ...]]
```

The `--strips*` family renders side-by-side patch-strip montages; see
"Side-by-side patch strips" below.

`RECONSTRUCTION1` is the reference; `RECONSTRUCTION2` is compared against it.

## Comparison Steps

The two reconstructions' images are paired by the hash of the image file
first, and then by name, as `sfm align` pairs them
([reconstruction-alignment.md](../../core/analysis/reconstruction-alignment.md#pairing-the-images-image_pairingrs)).
"Images present in both" below means the paired images. The "Finding matching
images" step prints the pairing's summary under the count of matching images
(`Images paired: 15 by file hash, 2 by name`).

1. **Alignment** — Computes a similarity transform (rotation, translation, scale) aligning
   the second reconstruction to the first from the shared images' camera poses.
2. **Camera intrinsics** — Compares focal length, principal point, and distortion parameters
   for matching cameras.
3. **Image poses** — For images present in both reconstructions, reports positional and
   angular differences after alignment. Position errors are reported relative to the reference
   **scene scale**: the root-mean-square distance of the reference's finite 3D points from
   their centroid. This makes the metric independent of each reconstruction's arbitrary SfM
   gauge, so a scene reconstructed 100× larger reports the same percentages. Rotation errors
   are in degrees and need no scaling.
4. **Fragment decomposition** — Decomposes the shared cameras into internally-rigid
   similarity components; see "Fragment decomposition" below.
5. **Feature usage** — Compares which features were triangulated in each reconstruction for
   shared images that use the same `.sift` file. Skipped (with a note) when either
   reconstruction stores no SIFT content hashes (e.g. an `embedded_patches` reconstruction).
6. **3D points** — Puts the two reconstructions' 3D points in correspondence and reports how
   many match / are unique to each side, plus the post-alignment distance distribution of
   the matched pairs (also reported relative to scene scale). Correspondences where either
   point is at infinity (homogeneous `w = 0`) are excluded from the distance statistics
   (their finite-vs-infinity distance is undefined) and reported separately. The overall
   relationship conclusion (`IDENTICAL` / `VERY SIMILAR` / `SIGNIFICANT DIFFERENCES`) uses
   scale-relative thresholds.

## Fragment decomposition

A single least-squares similarity fits the largest rigid subset of the shared cameras and
hides structural failures: a solve can consist of several internally-consistent **fragments**
at different scales and orientations, plus individually misplaced frames, while per-image
medians still look plausible. The decomposition surfaces both.

**Mechanism.** RANSAC over the not-yet-assigned shared cameras, repeated until exhaustion:

1. **Candidates** — every candidate similarity is estimated from a minimal subset of **two
   posed cameras**: the rotation comes from the camera orientations, the scale from the ratio
   of the center distances, the translation follows. All pairs are tried when there are few;
   otherwise a fixed-seed random sample of pairs (decomposition output is deterministic).
   Pairs with coincident centers (no scale constraint) are skipped.
2. **Consensus** — a camera supports a candidate when its position error is below
   `--fragment-pos-threshold` (default 3.5, as % of the reference scene scale — the same
   normalization the pose comparison uses) **and** its rotation error is below
   `--fragment-rot-threshold` (default 5 degrees).
3. **Extraction** — the largest consensus set is refit (a similarity estimated from all its
   members, re-collecting consensus until stable) and peeled off as the next component.
   The loop repeats on the remaining cameras until no consensus reaches
   `--fragment-min-size` (default 5) members.
4. **Outliers** — cameras left in no component are individual outlier frames.

**Report.** Components are listed largest-first with their camera count, first/last image
name, and internal position (% of scene scale) and rotation (degrees) error statistics under
their own transform. Every component after the first also reports its similarity **relative
to component 1**: the scale ratio, the rotation delta, and the **displacement** — the mean
distance between where component 1's transform and the component's own transform place its
cameras (% of scene scale). A raw translation is not reported: about the origin it would be
dominated by the scale mismatch. Outlier frames are listed by name (worst first) with their
position and rotation errors under component 1's transform. When the decomposition finds
more than one component or any outliers, the final conclusion adds a note.

**Echo verdict.** Every comparison prints a one-line echo verdict as a standard registration
check (whenever there are at least two shared cameras). A single rigid fragment is one
consistent gauge — reported as no echo. Otherwise it is an **echo**: part of the solve is
registered under a different similarity than the rest — a duplicated structure, as when a
capture returns to a viewpoint or a weakly-bridged arc is glued at the wrong relative pose.
The verdict quantifies it with the **largest fraction** (share of shared cameras in the
largest fragment) and the **echo offset** (median misplacement of the remaining cameras, % of
scene scale — secondary components by their displacement-vs-largest, outliers by their
position error). Both are available programmatically as `FragmentDecomposition.largest_fraction`
and `.echo_offset_pct`.

**Visibility.** The one-line echo verdict always prints. The detailed per-component/outlier
section is printed only when the decomposition finds something beyond a single all-inclusive
component — more than one component, or outlier frames — so a clean comparison's output stays
compact. `--fragments` forces the detailed section (including the single-component case).

## Point correspondence method

The 3D-point comparison (step 6) can correspond points two ways:

- **By feature index** (`--by-feature-index`) — keys observations on their feature index,
  which requires both reconstructions to reference the **same** `.sift` files (e.g. two solves
  over one workspace). Fast and exact, but yields no correspondences across different feature
  backends. An `embedded_patches` reconstruction has no feature indexes, so this option refuses
  one, naming `--by-coordinate`.
- **By keypoint coordinate** (`--by-coordinate`) — matches observations in shared images by
  *mutual nearest 2D keypoint* within `--pixel-threshold` pixels (default 2.0) and votes
  point-to-point. This works **across different SIFT backends** (e.g. COLMAP SIFT vs the
  sfmtool extractor), where the same scene keypoint lands at the same pixel under a different
  feature index. Keypoint coordinates are the ones each reconstruction holds inline, so two
  solves are compared by the pixels each was made from, also after the images' features have
  been extracted again. Only a `sift_files` reconstruction without inline keypoints, loaded
  from an older file whose `.sift` files could not supply them, has them read from its
  workspace's `.sift` files. A file that is then missing, or is not
  [the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only),
  is an error that names it. `--strips` matches the points this way too.

The default is **auto**: coordinate matching is used when every shared image uses a different
SIFT file (including when either reconstruction stores no SIFT content hashes at all),
otherwise feature-index matching.

## Side-by-side patch strips (`--strips`)

`--strips OUT.png` renders points where the two solves differ as a side-by-side patch-strip
montage — one point per row, the reference solve's views on the left and the target solve's on
the right. Each tile is the point's patch frame, or its measured patch surface, as one
observing view shows it, so a clean column means the solve placed a real, photoconsistent
surface point there. Each reconstruction's tiles are rendered in its own patch frames, and
the NCC is scored only where both tiles carry image data, as
[inspect-command.md § Tiles](inspect-command.md#tiles) says. The path's extension names the image
format; one that is not written is refused before the comparison ([Output paths that cannot be
written](../README.md#output-paths-that-cannot-be-written)). Missing directories are made.

Before rendering, each reconstruction's listed points are turned to their grown-plane normals
(`--strips-no-refine` to skip) by the op `refine_all_normals` with the normal op
`grown_plane_normal` and `point_indexes` set to the points in that reconstruction's column
([core/bench/refine-normals.md](../../core/bench/refine-normals.md) § "Python binding"). The
run reads each point's patch frame and keypoints, so a `sift_files` reconstruction is converted
to `embedded_patches` for it first (`SfmrReconstruction.to_embedded_patches` with
`extent_value` set to the strips' half-extent of 2.5 feature sizes, the size their tiles are
cut at, rather than the embedded-patch default of 7.5). The strips render each point the run
changed, one it turned or one whose measured patch surface it discarded, in the patch frame and
surface the run left it with: the grown-plane normal measures no surface, so such a point
renders flat. A point the run did not change keeps its stored frame and surface, and so does
every point of a reconstruction the
run refuses as a whole, with a line naming the column and the refusal (`--strips: kept the
reference normals as stored (…)`). The command then prints the run's mean agreement for each
reconstruction, the mean robust grid ZNCC of the turned points at their new planes, `n/a` when
no point was turned or the run was refused:

```text
  --strips: normal refinement mean agreement ref=0.85 target=0.85
```

Unlike `sfm xform --refine-normals` and `sfm render-patches`, which require an
`embedded_patches` reconstruction, `--strips` is deliberately ungated. It is a
dual-source diagnostic: given a solve that carries no stored patch frame it
builds one on the fly through the low-level `PatchCloud.from_reconstruction`,
which stays dual-mode
([`strips/_solve.py`](../../../src/sfmtool/strips/_solve.py)). The montage is
deeply `.sift`-tied — its frame sizing and its ranking metrics read feature
scales — and as a comparison tool it earns its keep directly on solves, with no
conversion step for the user to run (the normal refinement above converts a copy for its own
use only).

The strip view always puts points in correspondence by keypoint coordinate (the robust choice
across SIFT backends), independent of the `--by-coordinate`/`--by-feature-index` choice used for
the numeric comparison above.

By default (`--strips-rank overview`) the montage shows a few points from each of several
categories, each under a labeled divider: least aligned, narrowest/widest triangulation angle,
most peripheral, largest NCC gap, lowest NCC, and points **unique** to each solve. A unique
point appears in one column with the other left blank. `--strips-rank` can instead focus on a
single axis (below).

Images and `.sift` files are resolved from each reconstruction's `workspace_dir` (as with the
photometric `xform` filters), so the workspaces must still hold them. Points at infinity
(`w = 0`) are skipped — they have no finite surfel to render.

Both reconstructions read their photographs through one `PhotographCache` the run makes with
the default budgets, as the viewer reads them, so a photograph both read is decoded, or has its
mipmap made, once. A strip reads a photograph when it first renders a view of it, with
`ImagePyramidSet.read([path], cache=…)`, and samples it with
`OrientedPatch.render_view_tile(…, set, image_index=…)`; the normal refinement reads every photograph of its reconstruction with
`ImagePyramidSet.read(recon, cache=…)` and hands the set to `refine_normals`, and the strips
then read that set. A photograph out of core, one in a workspace with a side over 1536 px and no side of 1 px, is
read from its mipmap, made first when it is missing or stale
([mipmaps.md](../../core/camera/mipmaps.md)). In core the pixels are those of
`sfmtool.fileio.read_image_rgb`, so the montage is the one rendered from whole decoded arrays,
byte for byte. Once the strips are rendered the command prints the cache's whole decodes,
mipmaps made and budget, and, when it decoded the in-core photographs more times than there are
of them, the line saying so, both as [`sfm cluster-patches`](../image-feature/cluster-patches-command.md#process)
prints them, after `--strips: ` (`--strips: Photographs: 17 whole decodes, 0 mipmaps made,
cache budget 15.9 GiB`).

Each row is annotated with the post-alignment distance (as % of scene scale), and per solve
the patch photoconsistency NCC and the point's triangulation angle (`a=…°`, small = depth
weakly constrained by parallax).

`--strips-rank` selects what to surface: either `overview` (default, the multi-category sampler
described above) or a single quantity, ranked toward one end (`--strips-end high|low`, default
the axis's natural end):

| `--strips-rank` | quantity | natural end (default) |
|---|---|---|
| `distance` | post-alignment distance between the two solves' placement | high (least aligned) |
| `view-angle` | triangulation angle | low (parallax-starved) |
| `ncc` | per-solve patch photoconsistency (min of the two solves) | low (suspicious surfel) |
| `ncc-gap` | gap between the two solves' photoconsistency | high (quality differs) |
| `image-radius` | keypoint distance from the principal point | high (peripheral) |
| `feature-size` | keypoint feature size in image pixels | high (coarse/blurry) |
| `world-size` | feature size projected to a metric surface footprint (size·depth/focal) | high (large patch) |

`ncc` and `ncc-gap` render every candidate to score it, so they are slower than the
geometry-only axes. A candidate whose strip has no NCC in one solve or both, no pair of its
views sharing a sample both carry image data at, is left out of these two rankings and of the
overview's NCC categories.

The two columns are named `reference`/`target` by default (the per-row `R`/`T` and the
`reference-only`/`target-only` labels follow); `--strips-labels LEFT,RIGHT` renames them (e.g.
`--strips-labels OLD,NEW`).

Other options: `--strips-num` (rows, default 16), `--strips-views` (cap tiles per strip,
default 8), `--strips-context N` (render wider NxN-pixel context tiles with a green box on the
validated extent, `N` rounded down to an even number so the patch's square lines up with the
tile's samples; default 96, must exceed the 32px patch, 0 = off),
`--strips-refine/--strips-no-refine`.

## Usage Examples

```bash
# Compare two reconstructions
sfm compare sfmr/solve_001.sfmr sfmr/solve_002.sfmr

# Compare against ground truth
sfm compare ground_truth.sfmr sfmr/my_result.sfmr

# Always show the fragment decomposition, with a tighter consensus
sfm compare ground_truth.sfmr sfmr/my_result.sfmr --fragments --fragment-pos-threshold 2

# Force coordinate matching with a tighter threshold (e.g. comparing a COLMAP-SIFT
# solve against an sfmtool-SIFT solve of the same images)
sfm compare old.sfmr new.sfmr --by-coordinate --pixel-threshold 1.5

# Render the points the two solves place most differently as side-by-side patch
# strips, with wider scene context around each point
sfm compare old.sfmr new.sfmr --strips diff.png --strips-num 12 --strips-context 96
```
