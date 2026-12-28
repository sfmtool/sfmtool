# Cluster Patches: SIFT Clusters → Patch Clusters

A patch cluster is a group of matched keypoints, each a position and a 2×2
affine shape (for example SIFT detections read from `.sift` files), refined
against the image pixels: one member is the reference, and every other kept
member carries a photometrically refined affine warp that maps the reference's
patch into that member's image. This spec covers how a `.matches` file stores clusters and patch
clusters, and the `sfm cluster-patches` operation that produces the second from
the first.

## The Idea

[Track-cluster matching](../features/track-cluster-matching.md) materializes candidate
track clusters — groups of SIFT features across images that are likely
co-observations of one surface point — as its primary output, then flattens
them into pairwise matches for the legacy pipeline. The clusters themselves
carry more structure than the pairwise view: each is a proto-track, and each
member's SIFT detection carries a position and a 2×2 affine shape.

This spec turns a cluster of SIFT features into a **patch cluster**: a
reference member plus, for every other member, an affine warp that maps the
reference's local patch onto that member's image, photometrically refined and
vetted. A patch cluster is the 2D, pre-reconstruction analog of an
`embedded_patches` track — everything about the track's inter-view geometry
that can be known before any camera poses exist.

The 2026-07-09 experiments validated the approach against calibrated
`embed-patches` ground truth on seoul_bull, kerry_park (fisheye rig), and
dino_dog_toy:

- The true patch-to-patch warp at SIFT-patch scale is **affine to
  0.004–0.013 px** on all datasets, fisheye included. Perspective terms add
  nothing and overfit; the warp family stops at affine.
- Seeding from the SIFT affine shapes (`x_j = pos_j + A_j A_i⁻¹ (x_i −
  pos_i)`) and hill-climbing Gaussian-windowed ZNCC recovers the warp *shape*
  to 0.25–0.5 px and improves translation vs the detections (e.g. 0.38 →
  0.25 px against the refined tracks' consensus keypoints).
- Built on raw matcher clusters, >90% of track-covered clusters vet to a
  **pure subset of a single refined track** (median purity 1.0; 63–83%
  recover the full track). The dominant failure is over-culling, not
  contamination — the acceptance gate should stay permissive.
- Achieved ZNCC exceeds the ground-truth warp's own ZNCC; the score gates
  **match validity**, never warp correctness.
- A multi-view congealing pass adds nothing over pairwise refinement at
  raw-cluster sizes (2–5 members); consensus localization pays only after
  view expansion, which is downstream machinery's job.

## Decision: staged artifacts, one format

Two shapes were considered:

1. **A single operation** `(images + .sift files) → patch clusters`, matching
   and refinement fused.
2. **Staged**: persist the matcher's cluster output, then a separate
   operation enriches a clusters-bearing file into a patch-clusters-bearing
   file.

**This spec adopts the staged design**, with both new pieces as **optional
sections of the existing `.matches` format** rather than a new file type or a
hard "variant":

- Descriptor matching and photometric patch refinement have different inputs
  (descriptors vs image pixels), different costs, and different iteration
  cadences. The corpus-wide kd-forest matching is the expensive step; the
  experiments iterated the photometric stage dozens of times against fixed
  clusters. Fusing them forces a re-match per refinement-knob change.
- The staging mirrors the format's own two-view-geometries precedent: an
  enrichment stage that needs extra inputs is an *optional section*, written
  by producing a **new** write-once file ("one format, one reader, one
  writer" — see `specs/formats/matches-file-format.md`, Design Rationale).
- [track-cluster-matching.md](../features/track-cluster-matching.md) already declares the
  clusters "the matcher's primary output, kept so later consumers can work
  with the clusters themselves" — but today they are dropped after pair
  expansion. Persisting them is independently valuable (inspection,
  re-expansion with different parameters, future cluster-native consumers)
  and this operation is simply its first consumer.
- A monolithic operation still needs an on-disk output format, so option 1
  saves no format work — it only hides the intermediate.

A cluster-bearing file stores **clusters instead of the pairwise
expansion** — `clusters/` and `image_pairs/` are mutually exclusive, and every
`.matches` file carries exactly one of them as its correspondence backbone.
The expansion is deterministic and cheap (`clusters_to_pair_matches` already
exists), while storing both roughly doubles the correspondence payload with
derived values; per-pair data grows as Σ C(k,2) over cluster sizes versus the
Σ k the clusters themselves cost. Existing consumers (TVG verification,
`to-colmap-db`, solve) obtain pairs by calling the expansion at read time
through `sfmtool.feature_match.pairs_from_matches` — the single helper that
returns a pairwise file's stored arrays verbatim and expands a cluster file's
backbone, so consumer code has one path. Pair descriptor distances,
which the stored pairwise form carries, are recomputed from the referenced
`.sift` files when a consumer actually needs them (the files are already
located and content-hash-verified through the images section).

## Format: two new `.matches` sections

Both sections are now documented normatively in
[`specs/formats/matches-file-format.md`](../../formats/matches-file-format.md)
(file-structure tree, section details, metadata and content-hash fields,
constraints, and the version-3 migration notes); the summary below records the
design intent. The format version bumped to **3** with the
`sfmtool-matches-format` implementation. Version ≤ 2 files load unchanged; the
`image_pairs/` section, mandatory through version 2, becomes the stored-pairs
alternative to `clusters/` (exactly one of the two is present). The overall
content hash covers the present sections in the order metadata, images, pairs,
clusters, cluster_patches, two_view_geometries.

### `clusters/` — the matcher's primary artifact

Written by `sfm match --cluster` as that command's whole output, **in place
of** the `image_pairs/` section (which such a file omits entirely). CSR layout
identical to the in-memory `ClusterSet`:

```
clusters/
├── metadata.json.zst                    # cluster_count, member_count,
│                                        # matcher options (d, alpha, min_size, preset)
├── cluster_starts.{C+1}.uint32.zst      # cluster c owns members starts[c]..starts[c+1]
├── member_images.{M}.uint32.zst         # index into images/names.json.zst
└── member_features.{M}.uint32.zst       # feature index in that image's .sift
```

Constraints: `cluster_starts[0] == 0`, non-decreasing, ends at `M`; every
cluster has ≥ 2 members; `member_features[k] < feature_counts[member_images[k]]`.
Top-level metadata gains `"has_clusters": true`; the pairwise summary fields
(`image_pair_count`, `match_count`) are replaced by `cluster_count` and
`cluster_member_count` in cluster-bearing files.

**Pairs are a derived view.** The canonical expansion is the existing
`clusters_to_pair_matches`: every within-cluster cross-image member pair,
grouped and sorted per the `image_pairs/` ordering rules. The reader surfaces
this behind the same pairs API used for stored-pairs files. Because
`two_view_geometries/` arrays are keyed per stored pair, a cluster file
cannot carry TVGs directly; the geometric-verification step
(`sfm match --derive-pairs`) materializes the expansion — it reads a cluster
file and writes a new pairwise `.matches` file with `image_pairs/` +
`two_view_geometries/` (the write-once workflow, unchanged). The cluster file
remains the durable primary artifact; the verified pairwise file is the
COLMAP-facing derivative, produced on demand.

### `cluster_patches/` — the enrichment (requires `clusters/`)

Written by the cluster-patches operation into a **new** file that copies the
source file's images and clusters sections (write-once workflow, same as
adding TVGs). Arrays parallel the clusters' member arrays:

```
cluster_patches/
├── metadata.json.zst                    # refinement options (below) + summary counts
├── reference_members.{C}.uint32.zst     # global member index of each cluster's reference
├── member_status.{M}.uint8.zst          # enum, see below
├── member_zncc.{M}.float32.zst          # achieved windowed ZNCC vs reference (NaN if n/a)
└── member_shift_px.{M}.float32.zst      # translation drift from the SIFT seed (NaN if n/a)
```

The refined geometry is not in this section. It goes into the backbone's
`clusters/member_positions` and `clusters/member_affine_shapes`, which a
cluster file carries at every stage: the refinement's absolute position `p` and
absolute shape `S = W·S_ref` for every member its cascade measured, and the
detection the input carried for every member it did not. `member_status` says
which. The reference member's shape is `S_ref`, so the reference→member warp is
`W = S·S_ref⁻¹` and `x_member = W·(x − x_ref) + p`.

`member_status` holds one code per member, resolved through the
`member_status_names` legend in the section's metadata; the status names and
what each means are defined under
[`cluster_patches/member_status`](../../formats/matches-file-format.md#cluster_patchesmember_statuskuint8zst).
A patch cluster = the reference plus its `kept` members; statuses preserve the
rejected members so consumers can re-gate without re-running (the ZNCC/shift
arrays are the signals, mirroring how `match_descriptor_distances` enables
descriptor re-filtering).

The affine is stored fully absolute (a 2×3 in pixel coordinates) rather than
anchored/relative, so a consumer re-derives neither the SIFT seed nor the
reference row to use it. The last column is the member's **refined absolute
keypoint position** `p` (format version 4); the leading 2×2 is the member's
**absolute affine shape** `S = W·S_ref` — the map from the detector's
canonical unit frame onto that member's image pixels, for the refined
reference→member warp `W` and the reference feature's detector shape `S_ref`
(format version 5). A geometric consumer therefore reads every member's
position AND image-space extent (`S`'s column norms) straight from the array,
with no `.sift` file open. The reference row is `S_ref | x_ref`, its own
`.sift` shape and position, and it is what a consumer inverts to recover the
relative warp `W = S·S_ref⁻¹` (unavailable in a derived file whose reference
member is absent, where the absolute shapes and positions stay valid
regardless). Top-level metadata gains `"has_cluster_patches": true`.

A member carries one shape for its whole patch. A file written with
`--piecewise` also holds, for each kept member, a displacement, a ZNCC and a
status for each of the nine cells of its patch, the displacement measured from
where the member's stored shape places the cell (the per-cell
entries, [matches-file-format.md](../../formats/matches-file-format.md#per-cell-entries-optional)).
In such a file the kept members' shapes and positions are also the
piecewise refinement's: an affine map fitted to the cells' shifts moves a
member's shape wherever the whole-patch ZNCC does not fall, so a member's
stored shape can differ from the affine cascade's optimum. The piecewise
refinement is specified in
[cluster-patch-refinement.md](cluster-patch-refinement.md#piecewise-refinement);
once poses exist, [cell-plane-normals.md](cell-plane-normals.md) turns them into
a patch normal. A file written without `--piecewise` holds no per-cell
displacement.

## The operation

```
sfm cluster-patches -i clusters.matches -o patch-clusters.matches [options]
```

The command lives in
[cluster_patches.py](../../../src/sfmtool/_commands/cluster_patches.py) over the
driver [_cluster_patches.py](../../../src/sfmtool/_cluster_patches.py), which
calls the `patch::cluster_refine` kernel in
[cluster_refine.rs](../../../crates/sfmtool-core/src/patch/cluster_refine.rs), bound
as `sfmtool.matching.refine_cluster_patches`. It is a flat command in
the Image Feature category. Inputs: a clusters-bearing
`.matches` file plus the workspace images/`.sift` files it references.
Per cluster:

1. **Reference selection.** v1: the member with the largest SIFT scale
   (`√|det A|`). Known weakness: on kerry_park the largest-scale member is
   often an untracked feature; a smarter policy (e.g. highest median
   descriptor-space centrality or template self-agreement) is an open
   question, and the format is policy-agnostic (the reference is data).
2. **Seed.** For each other member, seed the warp from the SIFT affine
   shapes: `M₀ = A_member · A_ref⁻¹`, translation from the detections.
3. **Refine.** Hill-climb Gaussian-windowed ZNCC over a shift → similarity →
   affine cascade (never perspective) on a template spanning `patch_size`
   keypoint-frame units, centred on the reference detection. No multi-view
   congealing pass (see
   findings above).
4. **Vet.** Reject members below `min_zncc` or drifting more than
   `max_shift_scales` times their refined scale from the seed; keep at most one member per image (best
   ZNCC); record statuses and signals for the rest.

Defaults (from the experiment calibration):

| option | default | notes |
|---|---|---|
| `patch_size` | 12.0 | full template edge length, keypoint-frame units (halved to the kernel's `radius` half-width) — SIFT's ~12× descriptor window. 4 is too small for the affine DOF; larger templates vet members more selectively (the members a 12-unit template rejects that an 8-unit one accepts are disproportionately epipolar outliers against reference poses), while sizes past ~12 grow the unjudged drops from template support leaving the frame |
| `resolution` | 25 | template samples per axis |
| `min_zncc` | 0.85 | permissive by design — over-culling, not contamination, is the failure mode; downstream stages re-gate |
| `max_shift_scales` | 2.0 | in units of the member's refined scale `√\|det S\|`, because the share of wrong members follows the shift over the scale ([the shift gate](cluster-patch-refinement.md#acceptance)) |
| warp family | affine | fixed; similarity is a degenerate case the optimizer passes through |

The kernel belongs in `sfmtool-core` (a `patch::cluster_refine` sibling of
the existing keypoint kernels — it reuses the same ZNCC/rendering machinery),
exposed through `sfmtool-py`; the CLI command is thin orchestration, per the
repo's pattern. The kernel itself — Rust signatures, algorithm, bindings,
numerics and tests — is specified in
[cluster-patch-refinement.md](cluster-patch-refinement.md).

## Consumers

These read a cluster-patches file and count only the `reference` and `kept`
members unless a caller asks otherwise:

- [Cluster selection](../features/cluster-selection.md) derives a smaller
  cluster file by status, image and span predicates (file contract in
  [matches-file-format.md](../../formats/matches-file-format.md#cluster-selection-derived-files)).
  Consumers that admit a subset of clusters use it.
- [Cluster covisibility](../features/cluster-covisibility.md) counts the
  clusters each image pair shares, to pick mutually overlapping image groups
  before a solve.
- [Resect Image](../../gui/edits/resect-image.md) uses each cluster as a track
  of its own beside the reconstruction's tracks when it re-estimates an image's
  pose.
- The clusters stage of [building a track at a
  pixel](../bench/track-at-pixel.md#the-members) carries a pixel into the other
  members' images through their affine shapes.
- The clusters source of the [matching sources near a
  pixel](../bench/nearby-sources.md#the-clusters) triangulates the members of
  the clusters near a pixel into candidate points. It is the exception to the
  rule above: by default it also admits the members rejected after they were
  measured (for a low ZNCC, a large shift, or by either gate at the refined
  shape) and the unevaluated ones, and lets the triangulation drop the bad
  ones; its `kept` policy admits only the reference and the kept.
- [Source clusters](../analysis/source-clusters.md) takes a cluster selection
  drawn from the file and bands its clusters by feature radius, read off the
  members' affine shapes against the refine radius recorded in the
  `cluster_patches/` metadata.
- Resect Image, Create Track Here, which runs the track-at-pixel cascade, and Find Nearby
  Tracks read the cluster patches of a reconstruction's images from the workspace, where
  they are one of its [index files](../../gui/index-files.md). A run of any of the three
  that finds none builds them there, as the viewer's *Build Index Files* does.

`sfm match --derive-pairs`, `sfm embed-patches` and `sfm solve` do not read the
patch statuses or warps: the derived pairs come from every member of every
cluster in the file it is given, `embed-patches` builds each point's frame
from the reconstruction's own tracks and their `.sift` keypoints, and `solve`
refuses a cluster file. Using patch clusters in those three places is proposed
in
[../../drafts/cluster-patches-consumers-amendment.md](../../drafts/cluster-patches-consumers-amendment.md).

## Open questions

- Reference-selection policy (largest scale vs self-agreement/centrality) —
  measurable with the existing harness; the format does not constrain it.
- Whether the operation should also emit a per-cluster fused reference
  template (the 2D counterpart of a fused mean of a 3D point's views) for downstream photometric
  gates; deferred until a consumer needs it.
