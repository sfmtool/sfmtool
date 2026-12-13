# Findings: fix-1212-04-clusters-to-pair-matches-result

Findings found while making the change on the branch
`fix-1212-04-clusters-to-pair-matches-result` (`clusters_to_pair_matches`
validates its clusters in core and returns a `Result`).

## Spec

**The pair expansion of a cluster file pairs members on one image and keeps members' file order**

- **Location:** [`crates/sfmtool-core/src/features/cluster_match/mod.rs`](../crates/sfmtool-core/src/features/cluster_match/mod.rs),
  `clusters_to_pair_matches` (it emits `(images[a], images[b])` for every
  member pair `a < b` of a cluster); reached for every cluster `.matches` file
  through `pairs_from_matches` in
  [`src/sfmtool/feature_match/_pairs.py`](../src/sfmtool/feature_match/_pairs.py),
  which `sfm match --derive-pairs`, the COLMAP database setup, the matches
  merge and the analysis summary call.
- **Problem:** [`matches-file-format.md` § "5. Clusters"](../specs/formats/matches-file-format.md#5-clusters-backbone-alternative-b)
  defines a cluster file's pairwise view as "every pair of members of one
  cluster that lie on different images, grouped and sorted per the
  `image_pairs/` ordering rules", and lets a cluster hold several members of
  one image and list its members in any order (`member_images` has only the
  `< image_count` constraint). The expansion assumes the matcher's own
  clusters, which are sorted by image with one member per image: for a
  cluster that holds two members of image 3 it emits a pair `[3, 3]`, and for
  one that lists image 5 before image 2 it emits `[5, 2]`, so the pairs break
  the `i < j` rule `image_pairs/` requires and `PairMatches` documents. Read
  from the code; not confirmed which writer, if any, writes such a cluster,
  and not run on a file.
- **Proposed fix:** in the expansion, skip member pairs on one image and put
  each pair's lower image first (swapping its feature indexes with it), so
  the view is the one the format defines for every valid file; test it with a
  cluster that holds two members of one image and one listed out of image
  order. Alternatively, if the format means to forbid such clusters, say so
  in the format spec and refuse them in `validate.rs`, following
  `format-versions.md`.
- **Effort:** Low.
- **Risk:** Low; the matcher's own clusters expand as before.
