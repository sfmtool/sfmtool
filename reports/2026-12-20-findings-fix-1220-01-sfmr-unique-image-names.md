# Findings: fix-1220-01-sfmr-unique-image-names

Findings made while making the `.sfmr` writer, readers and verifier, and the
in-memory builders of a reconstruction, refuse a repeated image name, on
branch `fix-1220-01-sfmr-unique-image-names`, outside that change.

## Spec

**The `.matches` format and the `.kdf` reader accept a repeated image name**

- **Location:** [`specs/formats/matches-file-format.md`](../specs/formats/matches-file-format.md)
  § `images/names.json.zst` and `sfmtool_matches_format`'s writer, readers and
  verifier; [`specs/formats/kdf-file-format.md`](../specs/formats/kdf-file-format.md)
  (the `images/names.json.zst` row) and the image table's read in
  [`crates/sfmtool-kdf-format/src/read.rs`](../crates/sfmtool-kdf-format/src/read.rs).
- **Problem:** A `.sfmr` file now holds each image name once, and the `.kdf`
  writer refuses a repeated name, but the `.kdf` image table's read checks
  only the image name rule, and the `.matches` writer, readers and verifier
  do not check that names are unique at all, so a file from another writer
  with a repeated name reads. Code that finds a `.matches` or `.kdf` image by
  its name would take the first. Whether a `.matches` image list may hold a
  name twice is not stated either way. Read from the code, not confirmed by
  running.
- **Proposed fix:** Call `sfmtool_archive_io::validate_unique_image_names` in
  the `.kdf` image table's read and, if a `.matches` list also holds each
  image once, in the `.matches` writer, readers and verifier, stating the
  rule in each spec.
- **Effort:** Small.
- **Risk:** Low; check the checked-in files and every writer first.

**`format-versions.md` does not say when a reader may start refusing a file of a version it reads**

- **Location:** [`specs/formats/format-versions.md`](../specs/formats/format-versions.md)
  § "When a format's version changes" and § "The read window".
- **Problem:** The `.sfmr` reader now refuses a file whose image names
  repeat, and since #1310 one whose names break the image name rule, with no
  version change, though sfmtool 0.4.1's writer, reached through `from_data`
  or `clone_with_changes`, could write a repeated name at a version this
  reader reads. The version-change rule speaks only of what a reader of the
  previous version does with a new file, and the read window says a reader
  accepts every version the previous release wrote, so a reader of that spec
  cannot tell whether a rule that refuses some files of a version still read
  needs a new version. Such a file also has no upgrade path: `sfm ws upgrade`
  reads it with the reader that refuses it. No checked-in file breaks either
  rule.
- **Proposed fix:** State the case in "When a format's version changes": a
  rule, stated in the format spec, that refuses files no sfmtool command
  writes takes no version change, with these two rules as its examples, and
  say what a user holding such a file does.
- **Effort:** Small.
- **Risk:** Low.

## Hygiene

**Image pairing and the colour model's carry still handle a name that repeats within one reconstruction**

- **Location:** `pair_images` in
  [`crates/sfmtool-core/src/analysis/alignment/image_pairing.rs`](../crates/sfmtool-core/src/analysis/alignment/image_pairing.rs)
  ("A repeated name pairs once, its first unpaired image on each side") and
  [`specs/core/analysis/reconstruction-alignment.md`](../specs/core/analysis/reconstruction-alignment.md)
  § "The rule"; `settle_colour_model` in
  [`crates/sfmtool-py/src/reconstruction/clone.rs`](../crates/sfmtool-py/src/reconstruction/clone.rs)
  (its `taken` vector).
- **Problem:** A reconstruction loaded from a file or built by `from_data`,
  `clone_with_changes` or Add Images can no longer hold a name twice, so these
  rules for a repeated name describe a case those paths cannot produce. The
  `ImageSet` fields are public, so Rust code can still build such a value
  directly; the code is not wrong, only longer than the invariant needs, and
  the spec text reads as if a repeat were expected.
- **Proposed fix:** Decide whether every `ImageSet` must hold unique names (a
  checked constructor, or a debug assertion where a reconstruction is
  handed to these functions); if so, drop the repeated-name handling and its
  spec sentences.
- **Effort:** Small.
- **Risk:** Low.
