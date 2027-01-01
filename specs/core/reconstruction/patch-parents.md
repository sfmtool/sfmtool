# The parent of each patch

The patches of a reconstruction differ in size, and a small patch can be a part
of the surface that a larger one covers. The larger one is then the small
one's **parent**. A reconstruction records it per point, as the index of the
point whose patch is the parent. Point indexes change whenever an edit drops,
reorders or joins points, so each such edit has to move these links. This spec
says how they are held and the one rule by which every edit moves them.

What a parent means, and which columns are valid, is the format's
([../../formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#points3dpatch_parent_point_indexesnuint32zst-version-23-with-the-patch-frame)).
No operation makes a link, and no computation reads one: a caller sets them
through `clone_with_changes(patch_parent_point_indexes=...)`
([../../python-bindings.md](../../python-bindings.md#the-patch-parents)) or
in the file.

## Rust API

The column is a field of `PointSet`, and its methods are in
[`data/patch_parents.rs`](../../../crates/sfmtool-core/src/reconstruction/data/patch_parents.rs):

```rust
pub struct PointSet {
    // ...
    /// Per point, the point whose patch is the parent of its patch, or
    /// NO_PATCH_PARENT (0xFFFFFFFF). Some exactly with the patch frame.
    pub patch_parent_point_indexes: Option<Vec<u32>>,
}

impl PointSet {
    /// Give this set, built from `old`, the links the edit leaves.
    /// `point_rows[q]` is the point of `old` that new point `q` is.
    pub fn carry_patch_parents(&mut self, old: &PointSet, point_rows: &[Option<usize>]);
    pub fn validate_patch_parents(&self) -> Result<(), String>;
}
```

`carry_patch_surface`, which every whole-value edit already calls with the
same `point_rows` once its points and frames are final, calls
`carry_patch_parents`. An edit that calls the first needs nothing of its own
for the links:

```rust
let mut point_set = PointSet { /* the kept rows */ ..Default::default() };
point_set.carry_patch_surface(
    &before.point_set, &point_rows, &observation_rows, edit, progress)?;
// point_set.patch_parent_point_indexes now holds the moved links.
```

A point edit on an `EditedReconstruction` moves them through `delete_point`,
`replace_point` and, for a bench commit that absorbs points, the crate's
`join_points`. A record handed to `add_point` or `replace_point` carries no
parent, so a caller cannot break the column through one.

### Why it is shaped this way

- **One column of parents, not lists of children.** A child has one parent, so
  one index per point holds every link, and no second array can disagree with
  it. A patch on the border of two larger ones that lie side by side is a part
  of both, and names one of them.
- **An index on the point, not a table of patches.** A patch is columns of its
  point, so a parent that is a point has a position, a frame, a surface and a
  track with no new kind of row.
- **No stored depth.** It follows from the links, and a stored one would have
  to be rewritten for everything below a dropped parent.
- **No stored offset or strength.** How a child's position follows from its
  parent's belongs to an operation that would use it, and none does.

## The rule

An edit gives each old point a **landing**: its new index where both the point
and its patch are kept, and none otherwise. A link goes to the landing of the
nearest point up its chain that has one, starting with the parent it names, and
is removed where none has.

| Edit | What it does to the links |
|------|---------------------------|
| A point is dropped | its children go to its nearest kept ancestor, or become top-level |
| A point's patch is cleared, the point kept | the same, and the point's own link is removed |
| Points are reordered | every link is rewritten to the new index |
| A point is replaced (`replace_point`) | the new point has the old one's parent and children; where the new record has no patch, the children go on as for a dropped point |
| Points are joined (`join_points`) | the joined point has the children of all; its parent is the nearest ancestor of the patch it replaced that is none of the joined points and not inside one |
| A point is added | its patch has no parent |
| The patch frame is added to, or dropped from, the whole value | the column is added with every patch top-level, or dropped |
| The point set is built from scratch | every patch is top-level |

A link made by the rule skips over dropped points only, and the old links held
no cycle, so the new ones hold none.

The rule is written once, as `nearest_landings`, which takes the landings and a
function from a point to the next one up. The whole-value edits call it with
the old column for that function. The overlay calls it at materialisation, over
the indexes of the edited value, with a function that first looks for the point
that took a deleted one's place.

## Implementation notes

- **Cost.** `nearest_landings` passes each point once, so it is linear in the
  point count whatever the depth of the links, and it follows a chain with a
  loop rather than by recursion. Where no patch of the old value has a parent,
  which one scan of the column says, an edit fills the new column with
  `NO_PATCH_PARENT` and does nothing else.
- **A point edit costs the records it touches.** Finding the children of a
  deleted point would read the whole column, so no point edit does. The overlay
  keeps the old indexes and, per replaced or joined point, the index that took
  its place. Undo needs nothing, since each version of an overlay is a value of
  its own.
- **A clear is seen in the result.** `carry_patch_parents` reads which patches
  are left from the new set's `u` rows, so it has to run after the frames are
  final. An operation that turns a patch to zero rows needs no report of it.
- **A point selected twice** takes its children to the first of its rows.

## Testing

[`data/patch_parents/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/data/patch_parents/tests.rs)
covers the whole-value edits,
[`edited/patch_parents/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/edited/patch_parents/tests.rs)
the overlay, which a run of random edits compares with the rule worked out one
link at a time, and
[`test_patch_parents_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_patch_parents_rust_bindings.py)
the Python surface, `sfm inspect` and `sfm ws upgrade`.
