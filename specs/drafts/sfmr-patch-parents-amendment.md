# Patch parents in `.sfmr` (amendment)

**Status:** Draft

Amends [formats/sfmr-file-format.md](../formats/sfmr-file-format.md) §
"Points3D". A reconstruction's patches differ in size, and a small patch can
be a part of the surface that a larger patch covers. The file has no way to
say so. This draft adds one column, in every file that has patches, that gives
each patch the index of its parent, the larger patch whose surface it is a part
of, or `0xFFFFFFFF` where it has none.

Related: [two-tier-patch-density.md](two-tier-patch-density.md) samples one
patch at two densities over the same extent. A parent and its child are two
patches of different extents, each with a position, a frame and observations
of its own.

## The format text

The text below is written as it would stand in the format spec.

### `points3d/patch_parent_point_indexes.{N}.uint32.zst` (version 23+)

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint32` (little-endian)
- **Format**: the index into the `points3d/` arrays of the point whose patch
  is the parent of this point's patch. `0xFFFFFFFF` marks a **top-level**
  patch, which has no parent, and a point that has no patch.

A patch belongs to one point and has that point's index, so a patch's index is
a point index.

A parent states one thing: the child's patch is a part of the surface that the
parent's patch covers. Two patches that only overlap in a photograph, one in
front of the other, are not parent and child. Both are patches in full. Each
has its own row in every `points3d/` array and its own observations in
`tracks/`, and one image may observe both. The column fixes nothing: a
consumer that re-estimates the reconstruction may move either.

The links form a forest. A patch has at most one parent and any number of
children, a child may be a parent in turn, and the depth is not limited. The
children of a patch and the number of its ancestors are read from the column
and are not stored.

**Presence and validity.** The column is present exactly when
`points3d/metadata.json` has `has_uv_frames: true`, and absent otherwise, so it
needs no flag of its own. A file without a patch frame has no patches to link.
In a file with patches and no links every row is `0xFFFFFFFF`. A valid column
satisfies:

- every row is `0xFFFFFFFF` or below `point_count`;
- a point that has a parent has a patch (its `u` is non-zero), and so has the
  parent;
- following the parents from any point reaches a top-level patch. No patch is
  its own ancestor.

A reader and a writer both enforce these, and a verifier checks them off the
archive bytes.

That a parent is the larger of the two, that the child lies within its extent
and near its surface, and that the two are both finite or both at infinity
are **producer conventions, not format-enforced invariants**. They depend on
positions and frames that a consumer may re-estimate, and a file does not
become invalid because an estimate moved. Rows are in no order: a parent may
come before or after its children.

**What an edit does to them.** A consumer that reshapes a reconstruction and
writes it back keeps the links true:

- **Dropping or reordering points** rewrites every row to the new indexes. A
  child whose parent is dropped takes the nearest ancestor that is kept, and
  is top-level where there is none: a part of a part of a surface is a part of
  that surface.
- **Clearing a point's patch**, with the point kept, does the same to its
  children and makes the point's own row `0xFFFFFFFF`.
- **Joining two points into one** gives the children of both to the joined
  point. Its parent is the nearest ancestor of the point whose patch it keeps
  that is neither of the two points nor a descendant of either, or none.
- **Dropping or reordering images**, and **a similarity transform**, leave the
  column as it is, except where they drop points.
- **Rebuilding the point set from scratch**, where no mapping leads from the
  old points to the new ones, carries no links, and every patch is top-level.

### Hash

The array is hashed into `points3d_xxh128` in its lexicographic place, so it
needs no hash of its own.

### Version 22 → Version 23

| Entry | Version 22 | Version 23 |
|-------|------------|------------|
| `points3d/patch_parent_point_indexes` | Not defined | Present exactly when `has_uv_frames` is `true`: per point, one `uint32`, the index of the point whose patch is the parent of this point's patch, or `0xFFFFFFFF` |

Nothing else changes. A file of version 16 to 22 that has a patch frame reads
with every row `0xFFFFFFFF`, and a read followed by a write rewrites it at
version 23 with the column; one without a patch frame gains no column. A reader
and a verifier refuse a version 23 file that has a patch frame and not the
column, a file that has the column and no patch frame, and a file of an older
version that has the column.

The version changes because a file with patches must have the column, and the version is what
tells a reader whether a file must have it. Version 22 is one that no release
writes, but changing it in place would make a reader refuse the version 22
files that development builds have written.

## Why this shape

- **One column of parents, not lists of children.** A child has one parent, so
  one index per point holds the whole forest, and no second array can disagree
  with it.
- **An index on the point, not a table of patches.** The format stores a patch
  as columns of its point. A parent that is a point has a position, a frame, a
  surface and a track with no new kind of row.
- **Present with the patch frame, with no flag**, as
  `tracks/reference_observations` is. A file with patches and no links has one
  form, a column of `0xFFFFFFFF`, which compresses to almost nothing, and a
  file without patches carries nothing.
- **`0xFFFFFFFF` for none**, as `constraint_reference_images` and the
  annotations' absent endpoints store it.
- **No stored level.** The depth follows from the links, and a stored one
  would have to be rewritten for a whole subtree when a parent is dropped.
- **No stored offset or strength.** How a child's position follows from its
  parent's, and how strongly a solve ties them, belong to the operation that
  does it. Nothing uses them, so there is no evidence for what to store.

## What the change consists of

The version constant; the format crate's types, reader, writer, entry list and
verifier, with the conversion of older versions, which `sfm ws upgrade` uses;
the column on the in-memory reconstruction, with the edit rules above in each
operation that drops, reorders or joins points or clears a patch; its getter
and its keyword in `clone_with_changes`, `read_sfmr` and `write_sfmr`; its line
in `sfm inspect`; and tests of each validity rule, each edit rule, and a file
of an older version. No operation makes links in this change. A caller sets
them through the binding.

## Open questions

- **One surface, several parents.** A child on the border of two parents that
  lie side by side is a part of both, and has to name one. Whether a second
  link is worth its cost waits on an operation that would use it.
- **Merging reconstructions.** A merge that maps its inputs' points to the
  output's could carry their links. It carries no constraints today.
- **Which operations make links**, and what bundle adjustment does with a
  parent and a child that one image observes, whose pixels overlap. Neither
  changes what the column means.
