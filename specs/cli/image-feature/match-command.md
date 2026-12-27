# `sfm match` Command

## Overview

Matches SIFT features between image pairs and writes a `.matches` file. Requires a workspace
with previously extracted SIFT features. Uses COLMAP to perform the matching, except for the
track-cluster matcher and the experimental "flow" mode, which has some promise for videos.
An image whose `.sift` file is missing or older than the image is extracted first, with the
workspace's options, as `sfm sift --extract` extracts it, and the mipmaps of the
out-of-core photographs extracted are made after it
([sift-command.md § Mipmaps](sift-command.md#mipmaps)). A version 1 workspace is refused
before any work, naming the workspace file and sfmtool 0.4.1, the last release that upgrades it
([workspace.md § A command that uses a workspace requires version 2](../../workspace/workspace.md#a-command-that-uses-a-workspace-requires-version-2)).

The command is implemented in
[`_commands/match.py`](../../../src/sfmtool/_commands/match.py), which is a thin
Click wrapper over [`feature_match/_run.py`](../../../src/sfmtool/feature_match/_run.py)
(the matching methods) and
[`feature_match/_derive_pairs.py`](../../../src/sfmtool/feature_match/_derive_pairs.py)
(the `--derive-pairs` mode).

## Command Syntax

```bash
sfm match [PATHS...] --exhaustive | --sequential | --flow | --cluster [OPTIONS...]
sfm match --derive-pairs CLUSTERS.matches [-o OUTPUT.matches]
sfm match --merge FILE1.matches FILE2.matches ... -o OUTPUT.matches
```

`PATHS` are image directories or files; when omitted, the current directory is used
(except with `--merge`, which requires explicit `.matches` paths, and `--derive-pairs`,
which requires exactly one). An image that `PATHS` names more than once, such as
by its directory and by its own path, is matched once
([sift-command.md § Command Syntax](sift-command.md#command-syntax) says when two
paths name one image). A search of a directory leaves out the
[drawings](sift-command.md#drawings) that `sfm sift --draw` writes, and the
command prints how many. Exactly one matching method must be specified, or `--merge`
to combine existing `.matches` files.

`-r/--range` also accepts the name of one of the workspace's named image lists:
a value with a letter in it is a name, one name with one range narrows the
list, and a slice after the name (`'walk1[:30]'`) takes part of the list by
position. A list replaces `PATHS`, and giving both is an error; the workspace
is the one found from the current directory, and only the list's members that
are image files, without the drawings that `sfm sift --draw` writes and the
images of a [nested workspace](../../workspace/workspace.md#nested-workspaces),
are used, in the list's order or the slice's. The list's workspace is the one
the matches are written for. The rules and errors are in [the shared
`-r/--range` option](../README.md#the-shared--r--range-option).

## Matching Methods

| Method | Description |
|--------|-------------|
| `--exhaustive / -e` | Match every pair of images against every other |
| `--sequential / -s` | Match each image against its nearby neighbors in sequence order |
| `--flow` | Use dense optical flow to guide feature matching |
| `--cluster` | Cluster all images' descriptors at once (background-floor track-cluster matching) |
| `--derive-pairs` | Verify a clusters-bearing `.matches` file into the pairwise + two-view-geometry file COLMAP's mapper reads |
| `--merge` | Merge multiple `.matches` files into one |

Exactly one matching method must be given. Each method has its own tuning
options (`--sequential-overlap` for `--sequential`; `--flow-preset` /
`--flow-skip` for `--flow`; `--cluster-alpha` / `--cluster-d` /
`--cluster-preset` for `--cluster`). Passing a method-specific option without
its companion method is rejected with a `UsageError` rather than silently
ignored.

Every method writes exactly one `.matches` file, at `-o` or at a generated
default.

### The generated default name

`<YYYYMMDD>-<NN>-<method>-<descriptor>.matches`, where `YYYYMMDD` is the local
date, `NN` is one more than the largest counter of that date's `.matches`
names in the output directory, starting at `00` and written with at least two
digits, and `descriptor` describes the input images. The descriptor comes from
[`_generate_image_descriptor`](../../../src/sfmtool/_sfmr_naming.py), the same
function a generated `.sfmr` name uses, so both artifacts of one run describe
their inputs identically. The cluster matcher appends `-clusters` to the stem.

Each directory that holds images is its own sequence, named by its path
relative to the deepest directory that holds all the images, with the parts of
that path joined by `_` (`day1/shopA` becomes `day1_shopA`). Images on several
Windows drives or network shares have no such directory, so each directory is
then named by its whole path, starting with the drive letter (`C_day1_shopA`)
or with `UNC`, the server and the share (`UNC_nas_data_day1_shopA` for
`\\nas\data\day1\shopA`). This keeps the
frames of different videos apart: `sfm extract-frames` and `sfm pick-images
--new-workspace` write each video's frames into its own directory with the
same names (`frame_000001.jpg`, …), so the file names alone would merge them.

When all the images are in one directory, the descriptor comes from their file
names: `<prefix>_<range>` when they form a single numbered sequence
(`frame_1-50`, or `frame_1-177x4` for every fourth frame, with the range's `:`
step written as `x`), and `<first stem>-total-<n>-images` otherwise.

When the images are in several directories, the descriptor lists the
directories in sorted order, joined by `+`, and always ends with
`-total-<n>-images`, where `n` is the number of images. Each directory is
written as `<dir>-<prefix>_<range>` when its images are one numbered sequence,
and as `<dir>` alone otherwise; images directly in the common directory are
written without a `<dir>`, as their sequence or their first stem. Two videos'
frames give `shopA-frame_1-177x4+shopB-frame_50-81-total-77-images`. `+` is
the separator because the directory, prefix and range already use `-`, `_` and
`,`, and `+` is allowed in a file name on Windows, macOS and Linux.

The descriptor is at most 100 UTF-8 bytes, so the whole name stays inside the
255-byte or 255-character limit file systems put on one path component. A
descriptor that would be longer gives up detail in steps until it fits:

- One directory: a sequence whose range would be longer, such as an irregular
  list of picked frames, becomes `<prefix>_<first>-<last>-total-<n>-images`
  (`DinoLedge_1-1177-total-96-images`), and a prefix or first stem that still
  does not fit is cut short at a character boundary.
- Several directories: each sequence's range becomes its first and last frame
  (`shopA-frame_1-144+shopB-frame_1-144-total-24-images`); then each directory
  is named alone (`shopA+shopB-total-24-images`); then the name lists as many
  directories as fit and the count of the rest (30 directories give
  `video00+video01+video02+video03+video04+video05+video06+video07+video08+21-more-total-90-images`),
  and a first directory that does not fit even alone is cut short at a
  character boundary.

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--sequential-overlap` | int | 10 | Number of overlapping neighbors for sequential matching |
| `--flow-preset` | `fast` \| `default` \| `high_quality` | `default` | Optical flow quality preset |
| `--flow-skip` | int | 5 | Sliding window size for flow matching |
| `--cluster-alpha` | float | 0.8 | Background-floor radius multiplier for cluster matching |
| `--cluster-d` | int | 10 | Background rank: the d-th-nearest distance sets the floor for cluster matching. From 1 to 1023 |
| `--cluster-preset` | `accurate` \| `balanced` \| `fast` | `accurate` | Kd-tree forest preset for cluster matching |
| `--max-features` | int | | Maximum features per image |
| `--output / -o` | path | auto | Output `.matches` file path (default: timestamped, required for `--merge`) |
| `--range / -r` | string | | Range expression for file numbers, or the name of a named image list of the workspace, whose images are used in place of `PATHS`; one name with one range keeps the list's members whose frame number is in the range |
| `--camera-model` | choice | auto | Camera model to use (e.g., `SIMPLE_RADIAL`, `OPENCV`): it replaces the model EXIF inference picks, and refits to this model the camera a `.camrig` or `camera_config.json` supplies (see [Camera Intrinsics](#camera-intrinsics)). Accepts the same 14 COLMAP model names as `solve` and `camrig create`. |

`--cluster` has one more matcher option with no flag: the minimum cluster
size, fixed at 2. A cluster is kept only when it spans at least two images,
which is the smallest cluster that yields a pair match. The value is still
recorded as `min_size` in the file's matcher options (with `mode`, `d`, `alpha`
and `preset`), so a reader sees every parameter the clusters were built with.

`--max-features` and `--range` describe an image set being matched, so
`--derive-pairs` — whose image set is fixed by the clusters file it reads —
rejects them. `--camera-model` feeds geometric verification, so `--cluster`,
which verifies nothing, rejects it too; under `--derive-pairs` it selects the
model the two-view geometries are estimated with.

## Process

1. Loads workspace config and SIFT features
2. Populates a COLMAP database with images, cameras, keypoints, and descriptors
3. Runs the selected matching strategy
4. Computes descriptor distances for matched pairs
5. Writes a timestamped `.matches` file

`--cluster` is the exception: it opens no database and runs steps 1, 3 and 5
only, because the clusters it writes carry neither descriptor distances nor
two-view geometries.

## Geometric Verification

`--exhaustive`, `--sequential`, `--flow` and `--derive-pairs` verify their
matches with COLMAP's two-view geometry estimation, run with the default
`pycolmap.TwoViewGeometryOptions()`. `--exhaustive` and `--sequential` get it
from `pycolmap.match_exhaustive` / `pycolmap.match_image_pairs`; `--flow` and
`--derive-pairs` write their candidate matches into the database and call
`pycolmap.verify_matches` on the matched pairs. sfmtool sets none of the
verification options, so the models (fundamental, essential and homography
matrices), the inlier thresholds and the minimum inlier count are COLMAP's
defaults. The `.matches` file stores the candidate matches and, for each pair,
the two-view geometry with its inlier matches. `--cluster` verifies nothing.

The affine-shape filter in
[`feature_match/_geometric_filter.py`](../../../src/sfmtool/feature_match/_geometric_filter.py)
(by default, feature orientation difference at most 15 degrees, and, for
matches whose two rays meet at 5 degrees or more, a feature size ratio between
0.8 and 1.25) is not applied by `sfm match`. It is used by
[`sfm densify`](../reconstruction/densify-command.md) when
`--enable-geometric-filtering` is given, with the angle and size-ratio limits
set by its `--geometric-angle-diff-max` and `--geometric-size-ratio-max` flags.
That filter and the pose-guided sweep matcher it runs inside are described in
[descriptor-matching.md](../../core/features/descriptor-matching.md).

## Camera Intrinsics

Every mode that builds a COLMAP database with cameras (`--exhaustive`, `--sequential`,
`--flow`, and `--derive-pairs` for the images of its `.matches` file) sets up the cameras
by the rule `sfm solve` uses
([solve-command.md § Camera Rig Files](../reconstruction/solve-command.md#camera-rig-files-camrig)),
through the same `.camrig` resolution and database builders: each image takes its camera
from the `.camrig` covering it, one camera per single-sensor `.camrig` and one rig per
multi-sensor `.camrig`, whose sensors and frames the database holds as the solve's does;
else from the `camera_config.json` it resolves (closest-ancestor walk from its parent
directory up to the workspace root), one camera per resolved file
([`../../workspace/camera-config.md`](../../workspace/camera-config.md)); else from EXIF
inference, one camera that all such images share. The `.camrig` lines and messages call
the images the `images being matched`, or for `--derive-pairs` the `images of the
.matches file`, and when the `.camrig` files leave images uncovered, a line names how
many. `--cluster` builds no database and needs no camera, so it reads no `.camrig` and no
`camera_config.json`. Every mode but `--merge` stops before it reads any image when the
workspace root holds a `rig_config.json`, naming the `sfm camrig cp` command that
converts it
([workspace/rig-config.md § A `rig_config.json` in a workspace](../../workspace/rig-config.md#a-rig_configjson-in-a-workspace)).

With `--camera-model`, the camera a `.camrig` or a `camera_config.json` supplies is refit
to that model and the refit camera is used in its place, with one report line per refit camera and an
error naming the camera when the fit is refused, exactly as
[solve-command.md § Camera Intrinsics](../reconstruction/solve-command.md#camera-intrinsics)
describes.

## Sequential Matching

`--sequential` matches each image with its neighbours in the
[image name order](../../formats/archive-io-crate.md#image-name-order), so a
video's frames are matched along their sequence even when their numbers
outgrow their zero padding. The pairs are `sequential_image_pairs`
([sequential.rs](../../../crates/sfmtool-core/src/features/feature_match/sequential.rs))
over the frames of the database: a rig frame of a multi-sensor `.camrig` is
one frame holding its images, and every other image is a frame of its own,
the frames in the order of their first image. Every two images of one frame
are a pair, and every image of a frame pairs with every image of the frames
`1, 2, 4, …, 2^(N-1)` places after it, for `--sequential-overlap N`. COLMAP
matches and verifies those pairs (`pycolmap.match_image_pairs`, from a pair
list), with its default matching and verification options.

These are the pairs COLMAP's own sequential matcher makes with
`quadratic_overlap` and rig images expanded. sfmtool does not call that
matcher because it orders images by plain name order, which pairs
`frame_10000.jpg` beside `frame_1018.jpg`; on names whose plain order is the
image name order the two give the same pairs, which
[test_match_image_name_order.py](../../../tests/matching/test_match_image_name_order.py)
checks against COLMAP's matcher. COLMAP reads the pair list one pair per line,
the two names separated by a space, and skips a line naming an image it does
not hold, so while it matches, each image in the database is named by its ID
(`image-<id>`) and its own name is put back afterwards: a name holding a space
is matched like any other.

## Cluster Matching

`--cluster` uses the background-floor track-cluster matcher: instead of
enumerating image pairs, it concatenates every image's descriptors into one
corpus, queries each descriptor's nearest neighbours over a randomized kd-tree
forest, and keeps the cross-image neighbours within `--cluster-alpha` × its
`--cluster-d`-th-nearest distance (its *background floor*). Those candidates
are materialized into track clusters, and the clusters are the output. Image
pair selection falls out of the clustering — the pairs are exactly those that
share a cluster — and is derivable from the file at any time.

### One output: the clusters-bearing `.matches`

`--cluster` writes a single file — clusters backbone, no pairs, no two-view
geometries, carrying `matching_method: "cluster"`, the matcher's options, and
`cluster_count` / `cluster_member_count` metadata. Default path: the workspace
`matches/` directory, with the usual timestamped stem plus a `-clusters`
suffix; `-o` names it explicitly.

The file feeds cluster-native consumers (`sfm cluster-patches`,
`sfm estimate-intrinsics`, inspection) directly, and pairwise consumers derive
pairs from it at read time via `sfmtool.feature_match.pairs_from_matches` —
`sfm to-colmap-db` reads it unchanged. Images are listed in the
[image name order](../../formats/archive-io-crate.md#image-name-order), the
order of the images of every `.matches` file `sfm match` writes, so indices
stay comparable with any file derived from it.

**The run is deterministic.** Nothing on this path consults a COLMAP database
or `pycolmap`; the same corpus and options produce the same backbone bit for
bit. Geometric verification, the one nondeterministic step, lives in
[`--derive-pairs`](#derive-pairs).

The clustering uses no intrinsics or poses, so `--camera-model` is rejected
with `--cluster`: it would be inert. It applies to `--derive-pairs`, which
estimates the two-view geometries.

See [`../../core/features/track-cluster-matching.md`](../../core/features/track-cluster-matching.md)
for the algorithm design, empirical justification, and the production API.

## Derive Pairs

Two-view geometries exist for COLMAP's mapper, which reads its correspondence
graph from the database's two-view geometry table. Nothing in sfmtool's own
pipeline consumes them, so verification is a COLMAP-boundary concern rather
than a matcher concern, and `--derive-pairs` produces the boundary artifact on
demand:

```bash
sfm match --derive-pairs matches/my-clusters.matches
```

The one positional argument is a clusters-bearing `.matches` file. Anything
else — image paths, several paths, or a `.matches` file that stores pairs
rather than clusters — is rejected with a `UsageError`. The output is the
verified pairwise + two-view-geometry
`.matches` file, at `-o` or, by default, under the workspace's `tvg-matches/`
directory named after the input's stem with a trailing `-clusters` removed
(so `matches/kerry_park-clusters.matches` →
`tvg-matches/kerry_park.matches`).

The derivation expands the clusters into per-image-pair matches, writes them
with the features the clusters file was matched on (the `.sift` files in the
feature folder it records, checked against its content hashes as `sfm solve`
checks them, see
[solve-command.md § From a `.matches` file](../reconstruction/solve-command.md#from-a-matches-file))
and the workspace's cameras into a throwaway COLMAP database,
runs `pycolmap.verify_matches` over exactly the derived pair list, and reads
the surviving matches back with their geometries. Verification culls pairs
below COLMAP's `min_num_matches`, so the output's pairs are a subset of the
expansion, with identical match sets on every surviving pair.

The output inherits the source's `matching_method`, matcher options and
workspace block, and records where it came from under
`matching_options["derived_pairs"]`:

```json
{
  "derived_pairs": {
    "source_path": "../matches/kerry_park-clusters.matches",
    "source_content_xxh128": "9a51..."
  }
}
```

`source_path` is relative to the output file's directory and
`source_content_xxh128` is the source's whole-file hash, the same pair of
facts a derived cluster selection records (see
[`../../formats/matches-file-format.md`](../../formats/matches-file-format.md)).

**Rig same-frame pair exclusion is not applied.** The stored clusters are the
raw matcher output, and the derivation verifies every pair they produce; for a
multi-sensor rig, the same-frame `(i, j)` exclusion (back-to-back sensors with
no shared view) is applied only by the in-solve cluster matching mode, which
matches into the solve's own database. A consumer that needs the exclusion
applies it itself.

`sfm solve` refuses a clusters-bearing `.matches` file and names this mode,
rather than handing the mapper a database with an empty correspondence graph.

## Merge

`--merge` combines multiple `.matches` files into a single file. This is useful
for combining results from different matching strategies (e.g., sequential + exhaustive)
before running a solve.

The merge process:
- Builds a unified image list from all input files, in the
  [image name order](../../formats/archive-io-crate.md#image-name-order)
- Validates that images with the same name have identical SIFT content hashes
- Concatenates matches for each pair across all input files
- Deduplicates matches with the same feature index pair (keeps lowest descriptor distance)
- Preserves two-view geometry (TVG) data when present in any input file
  - For pairs with TVG in multiple inputs, keeps the TVG with the most inliers
  - Handles index remapping by transforming F/E/H matrices and inverting poses as needed
- Records source file names and methods in the output metadata

## Usage Examples

```bash
# Exhaustive matching (small datasets)
sfm match --exhaustive

# Sequential matching for ordered image sequences
sfm match --sequential --sequential-overlap 20

# Flow-based matching for video frames
sfm match --flow --flow-preset high_quality --flow-skip 10

# Background-floor track-cluster matching, then the COLMAP boundary file
sfm match --cluster images/ -o matches/my-clusters.matches
sfm match --derive-pairs matches/my-clusters.matches

# Match a subset of images
sfm match --exhaustive --range 1-100 --max-features 4096

# Match the images of a named image list
sfm match --exhaustive -r walk1_sharp

# Merge matches from different strategies
sfm match --merge seq.matches exhaustive.matches -o combined.matches
```
