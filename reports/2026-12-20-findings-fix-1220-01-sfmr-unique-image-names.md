# Findings: fix-1220-01-sfmr-unique-image-names

Findings made while making the `.sfmr` writer, readers and verifier, and the
in-memory builders of a reconstruction, refuse a repeated image name, on
branch `fix-1220-01-sfmr-unique-image-names`, outside that change.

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
