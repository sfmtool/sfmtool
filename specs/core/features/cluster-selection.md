# Cluster Selection

Cluster selection takes the contents of a cluster-backbone `.matches` file and
produces a new, writable set of contents holding only the clusters and members
that pass a predicate on member status, image name, source cluster id and the
number of distinct images a cluster spans. Consumers use it to get a smaller,
self-contained working set, such as the clusters seen in a chosen group of
images, without changing the source file. It is a filter: nothing is
reordered or ranked. Two orderings of a selection, the canonical member
order and the member-count rank, are accessors on the result
([Orders](#orders)).

The output is an ordinary `.matches` file whose file-level contract —
provenance record, sentinel scoping, verifiability — is specified in
[matches-file-format.md](../../formats/matches-file-format.md#cluster-selection-derived-files).
This document specifies the operation itself.

## Interface

The operation is `MatchesData::select_clusters(&ClusterSelect)` in
[`select.rs`](../../../crates/sfmtool-matches-format/src/select.rs) of the
`sfmtool-matches-format` crate. It returns a new `MatchesData` and leaves the
source untouched; writing the result is the caller's choice. Python reaches it
as `MatchesFile.select_clusters` in
[`matches_file.rs`](../../../crates/sfmtool-py/src/fileio/matches_file.rs), which
returns a new `MatchesFile` handle. `select.rs` also holds the decode
accessors described [below](#decode-accessors), and
[`member_order.rs`](../../../crates/sfmtool-matches-format/src/member_order.rs)
holds the two [orders](#orders).

## Options

- `min_span` — the minimum number of distinct selected images a cluster's
  kept members must span (≥ 2, since every written cluster needs ≥ 2 members)
- `restrict_images` — an optional set of image **names**; every requested
  name must exist in the source file, and a repeated name counts once
- `restrict_cluster_ids` — an optional set of **source** cluster ids; every
  requested id must be a valid cluster index of the source, and a repeated id
  counts once
- `accepted_statuses` — the member statuses that survive (default
  `reference` + `kept`); ignored when the source has no `cluster_patches/`
  section (every member is then a candidate)

## Semantics

Applied in order:

1. Clusters whose `reference_members` entry is `0xFFFFFFFF` in the source are
   dropped (only when the source carries `cluster_patches/`).
2. When cluster-restricted, clusters whose source id is not in
   `restrict_cluster_ids` are dropped. The id restriction composes with the
   image restriction; each applies its own axis.
3. Per cluster, a member is kept iff its status is accepted **and**, when
   restricted, its image is in the restriction. Restriction happens before
   the span test, so span counts distinct **selected** images.
4. A cluster survives iff its kept members span ≥ `min_span` distinct
   selected images.
5. Surviving clusters and members are densely renumbered in source order
   (cluster order and within-cluster member order are preserved), and
   `reference_members` global indexes are remapped accordingly. Every
   member-parallel array is gathered by the same survival mask — the
   backbone's `member_positions` / `member_affine_shapes` included — so a
   selection is itself a writable cluster file whose members keep the values,
   and the stage, the source gave them.
6. When image-restricted, the image table becomes **exactly** the requested
   set, in source file order: requested images keep their row even if no
   member references them, all other images are dropped, and every parallel
   image array (`names`, `feature_tool_hashes`, `sift_content_hashes`,
   `feature_counts`, `image_dims`) plus `clusters/member_images` is
   renumbered consistently. A cluster-id restriction alone leaves the image
   table untouched.

Step 5 renumbers densely, so a cluster id is meaningful only inside the
selection that produced it. A consumer holding per-cluster evidence computed
against the source applies it **before** the selection, or carries it as a
per-cluster attribute compressed by the same survival mask; the derived file
records no cross-numbering correspondence.

## Absent references

A cluster can lose its reference member in two ways: an image
restriction drops it because its image is not selected, or `accepted_statuses`
leaves out `reference`, which drops every reference member. The cluster still
survives when its other kept members span `min_span` images. The derived file
does not keep the dropped reference; it records `reference_members[c] =
0xFFFFFFFF` instead, under the derived-file sentinel reading scoped by the
format specification. The kept members still carry their absolute positions
and absolute shapes, which stay valid without the reference; only the
reference-relative warp becomes unrecoverable.

## Provenance

The operation records its source and the options it was called with in the
derived file's top-level metadata, as the provenance record under
`matching_options["cluster_selection"]`. The record's keys, an example, and the
`source_selection` nesting are defined once, in
[matches-file-format.md](../../formats/matches-file-format.md#cluster-selection-derived-files).

A selection may itself be selected again, narrowing a working set the caller
already holds without re-deriving it from the archive. The source is then an
unwritten derivation whose `content_xxh128` is empty, which is why the record
nests the source's own record: the chain still names the archive it started
from. The operation writes a `restrict_cluster_ids` key only when a cluster-id
restriction was requested. The counts, the section flags and the format version
describe the derived file; all other metadata, the timestamp included, is
inherited from the source. The derived file's own content hashes are empty
until it is written, and are computed then. The source file is never modified.

A selection is a working view, not a replacement archive: non-accepted
members are gone, so per-member evidence for re-gating is absent from the
derived file. Consumers needing it return to the source named by
`source_content_xxh128`.

## Decode accessors

Alongside the selection, the reader exposes the derived quantities consumers
otherwise re-implement:

- member positions and member affine shapes — the backbone's own arrays, whose
  content is the file's stage (detections in a matcher output, the refinement's
  answer where its cascade measured in a cluster-patches one). The
  reference→member warp, where needed, is `S·S_ref⁻¹` via the cluster's
  reference member's shape
- per-cluster worst consistency — the maximum finite
  `member_consistency_residual` over each cluster's members (`inf` when no
  member has a finite residual). The residuals live in `cluster_patches/`, so
  a file without that section has none: the Rust accessor returns `Ok(None)`
  and the Python one raises `ValueError`
- `refine_radius` — the refinement patch half-width, read from either
  `refine_options` key by the rule under
  [`cluster_patches/metadata.json.zst`](../../formats/matches-file-format.md#cluster_patchesmetadatajsonzst);
  `None` when `refine_options` holds neither key as a number

## Orders

A selection keeps the order its source lists clusters and members in. Two
accessors give orderings that depend only on its content: a permutation of
the members, and each cluster's rank by member count. Both are computed
from the arrays the handle holds, change nothing the handle stores, and are
available on any cluster-backbone `MatchesData`, a selection or a file as
read.

```rust
impl MatchesData {
    pub fn canonical_member_order(&self) -> Result<Array1<u32>, MatchesError>;
    pub fn cluster_member_count_rank(&self) -> Result<Array1<u32>, MatchesError>;
}
```

Python reaches them as `MatchesFile.canonical_member_order()` and
`MatchesFile.cluster_member_count_rank()`, which return `int64` arrays and raise
`ValueError` where the Rust returns an error.

```python
selection = MatchesFile(path).select_clusters(min_span=2)
order = selection.canonical_member_order()
images = selection.member_images[order]
positions = selection.member_positions()[order]
rank = selection.cluster_member_count_rank()
```

### Canonical member order

`canonical_member_order` returns a permutation of the member indexes, one
entry per member: entry `k` is the index, in the handle's own member order, of
the member that takes row `k`. A caller indexes every member-parallel array
with it. Clusters keep their order and their member ranges, so
`cluster_starts` describes the permuted rows unchanged.

Within a cluster the members are ordered by these keys, each deciding only
where the ones before it tie:

1. the cluster's reference member first;
2. image index, ascending;
3. position `x`, ascending;
4. position `y`, ascending;
5. the handle's own member order.

A cluster with no reference member (the `0xFFFFFFFF` sentinel, or a file with
no `cluster_patches/` section) orders by keys 2 to 5. The positions compare
as stored: `-0.0` equals `0.0`, and a `NaN`, which no written file holds,
sorts after every number.

The order is a function of the members' content. Two files that list the same
members of a cluster in different orders give the same rows once each is read
through its own permutation, except among members equal on keys 1 to 4, which
a selection of `reference` and `kept` members never has, because it holds at
most one member per image in a cluster. This matters to a consumer whose
result depends on row order: one that takes each cluster's first row as its
reference observation, or one that sums rows and stops at a cap. Read in this
order, the first row of every cluster that has a reference is that reference.

It is a permutation, not a reordered handle, so the handle's accessors and
`reference_members`, which indexes the handle's own member order, keep their
meaning, and a caller holding its own member-parallel array reorders it with
the same index.

A `reference_members` entry counts when it is a member index of the handle,
whichever cluster holds that member. A valid file names a member of the
entry's own cluster, so the two readings differ only on arrays built in memory
that no writer accepts.

### Member-count rank

`cluster_member_count_rank` returns one rank per cluster: the cluster's place,
from 0, when the clusters are ordered by member count, largest first, with
the lower cluster index first among clusters of equal count. A consumer with
a budget of `N` clusters takes clusters in this order: it keeps those whose
rank is below `N`, and one that truncates rows sorts them by their cluster's
rank.

The rank reads the member count, not the number of distinct images. In a
selection of `reference` and `kept` members of a cluster-patches file the two
are equal, since such a cluster holds at most one of those members per image,
and the rank then orders clusters by the number of images they span. In a
handle that holds several members of a cluster on one image they differ, and
the rank follows the member count.

## Errors

The operation fails on a pairs-backbone source, on `min_span < 2`, on a
`restrict_images` name absent from the source's image table, and on a
`restrict_cluster_ids` id outside the source's cluster range.

`MatchesData` has public fields, so a Rust caller can build a source whose
arrays disagree with one another. The operation and the per-cluster worst
consistency accessor return `MatchesError` for such a source, with the
writer's message for the same fault: image arrays of different lengths
(`ShapeMismatch`), a `clusters` or `cluster_patches` array whose length is not
the cluster or member count (`ShapeMismatch`), and, as `InvalidFormat`, a
`cluster_starts` that is not a CSR offset array over the members, a cluster of
fewer than two members, a member whose image or feature index is out of range,
a `NaN` in the members' positions or affine shapes, and an image name that
repeats another. The counts are read
from the arrays (`image_names`, `cluster_starts`, `member_images`), not from
the metadata, and the members' positions and affine shapes may be absent. A
source that `read_matches` returned passes these checks, and so does every
selection of a source that passes them, so `MatchesFile` never raises for
them.

`canonical_member_order` and `cluster_member_count_rank` fail on a
pairs-backbone source and on `cluster_starts` that is not an offset array over
the members; `canonical_member_order` also fails on a cluster backbone with no
member positions. Their `cluster_starts` check is the one the reader, the
writer and the selection apply (`cluster_starts_error` in
[`validate.rs`](../../../crates/sfmtool-matches-format/src/validate.rs)), with
the same messages, but without the two-member minimum and without the other
checks of the selection: the two orders read only the offsets, the members'
images and positions and the reference members, so they accept an in-memory
source that holds a cluster of one member or of none, or a `NaN` position.
