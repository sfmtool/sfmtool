# Findings: fix-1220-23-kdf-tree-index-none

Findings made while making `KdfFile::chunk_count` and `tree_node_count` return
`None` for a tree index past the forest, on branch
`fix-1220-23-kdf-tree-index-none`, and outside that change. Both findings below were confirmed by running the reader on crafted
files.

## Hygiene

**Bound the entry names `KdfFile::open` builds from a file's declared counts**
- Location: `crates/sfmtool-kdf-format/src/read.rs` (`KdfFile::open`, which calls `expected_entries` before it checks `max_address_map_bytes`; `expected_entries`, the loop over the origin blocks). Python reaches it by opening a `sfmtool.spatial.LazyKdForest`.
- Problem: `expected_entries` inserts two names into a `HashSet` for every origin block that `metadata.json` declares, and nothing before it limits `feature_count` or compares the number of blocks with the number of entries in the archive. A small file with SIFT sources whose metadata declares 4,294,967,295 features and an `origin_block_rows` of 1, with digests that match it, passes `validate_metadata` and then asks for about 8.6 billion strings, so the process runs out of memory where it should return an error ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). Checking `max_address_map_bytes` first is not enough by itself: its default still admits about 160 million features, which is 320 million names.
- Proposed fix: compute the number of entries the metadata implies by arithmetic and refuse a file whose archive does not hold that many before building any name. Keep the "archive entry set mismatch" message for such a file, which `missing_unexpected_and_duplicate_entries_are_rejected` asserts. Have the message also give the two entry counts, and assert them in the test, since a build without the fix returns the same mismatch without them; use a declared count small enough that such a build finishes.
- Effort: low.
- Risk: low.

**Refuse a generic `.kdf` whose metadata has `origin_block_rows`, which makes `verify_kdf` panic**
- Location: `crates/sfmtool-kdf-format/src/read.rs` (`validate_metadata`, the "invalid SIFT source metadata" check); `crates/sfmtool-kdf-format/src/verify.rs` (`verify_kdf_counts`, `expect("SIFT mode")`). Python reaches it through `sfmtool.fileio.verify_kdf`.
- Problem: the check refuses a file with `feature_source` `"none"` only when it has both `origin_block_rows` and `workspace`. One with `origin_block_rows` alone opens, and `verify_kdf_counts` then expects origins that `resolve_origins` returns as `None`, so verification panics ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). Confirmed by running: Python raises `PanicException: SIFT mode`.
- Proposed fix: require each of `origin_block_rows` and `workspace` to be present exactly when `feature_source` is `"sift_files"`, and state that in `specs/formats/kdf-file-format.md`. Test with a rehashed generic file that has each field alone, asserting "invalid SIFT source metadata" from `open`.
- Effort: low.
- Risk: low.
