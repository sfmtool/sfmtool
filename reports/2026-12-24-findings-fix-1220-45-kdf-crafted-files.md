# Findings: fix-1220-45-kdf-crafted-files

Findings made while making `KdfFile::open` and the `.kdf` verifier refuse
crafted files without a panic or running out of memory, on branch
`fix-1220-45-kdf-crafted-files`, and outside that change. All three were
confirmed by running the code.

## Hygiene

**Bound the memory that parsing a `.kdf`'s JSON entries takes, not only their text**
- Location: `crates/sfmtool-kdf-format/src/read.rs` (`parse_metadata_of_a_read_version`, which parses `metadata.json` into a `serde_json::Value`; `read_image_table`, which parses `images/names.json` into a `Vec<String>` before it compares the length with `image_count`); `crates/sfmtool-kdf-format/src/types.rs` (`KdfOpenOptions::max_metadata_bytes`, 384 MiB by default).
- Problem: `max_metadata_bytes` limits the decoded text, and the parsed form is many times larger. Measured on a generic file of 8,824 bytes whose `provenance` is an array of 7,000,000 zeros, 21 MB of text: opening it raised the process's peak committed memory by 1.75 GB. Text that repeats compresses to almost nothing, so a file of well under a megabyte can hold text up to the limit, about 18 times that, which would exhaust the machine's memory where the reader should return an error ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). The image names have the same shape, two or three bytes of text for each `String`; that case was read from the code and not measured.
- Proposed fix: read `version` and the typed fields without building a `Value` of the whole document, keep `provenance` as text until a caller asks for it, compare `image_count * 32` with the budget before the names are parsed and stop the parse at the first name past `image_count`. Then consider whether the 384 MiB default is still needed.
- Effort: medium.
- Risk: low.

**Make `KdForest::read_kdf` check a `.kdf`'s descriptor blocks before it allocates the whole corpus**
- Location: `crates/sfmtool-core/src/features/kdforest/persistent.rs` (`KdForest::read_kdf`, `vec![S::ZERO; n_points * dim]`). Python reaches it through `sfmtool.fileio.read_kdf`.
- Problem: `feature_count * dimension` is only declared when the vector is allocated. Opening the file has checked `feature_count` against the row map, but nothing has compared `dimension` with a descriptor block. Measured on a file of 20,000 features whose `dimension` was changed to 65,535 and whose corpus entry was renamed to match: `read_kdf` committed 1.3 GB and then refused block 0 for its length. Larger declared counts ask for terabytes, and an allocation that fails aborts the process, which Python cannot catch.
- Proposed fix: decode every descriptor block once, or read the content size in each block's frame header, before allocating, and allocate with `try_reserve_exact`, returning `KdfError::ResourceLimit` when it fails.
- Effort: low.
- Risk: low.

**Make the `.kdf` writer pack a deep tree without recursion**
- Location: `crates/sfmtool-kdf-format/src/write.rs` (`subtree_weight` and `collect_preorder`, called by `pack_tree`).
- Problem: both recurse once per tree level, and the format allows a tree that is not balanced. `write_kdf` with a valid `KdfForestData` whose one tree is a chain of 200,000 leaves overflows the stack in a test thread and ends the process (`STATUS_STACK_OVERFLOW`); a chain of 3,000 leaves is written and verifies ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). It takes a Rust caller that passes its own tree, or a file with such a tree that `KdForest::read_kdf` loaded and that is then written again; the second route was not run.
- Proposed fix: compute the weights over a node order from an explicit stack, as `validate_tree` in the same file walks the tree, and collect the preorder the same way.
- Effort: low.
- Risk: low.
