# Findings: fix-1220-23-kdf-tree-index-none

Findings made while making `KdfFile::chunk_count` and `tree_node_count` return
`None` for a tree index past the forest, on branch
`fix-1220-23-kdf-tree-index-none`, and outside that change. The finding below
was made by reading the code, not by running it.

## Hygiene

**Bound the entry names `KdfFile::open` builds from a file's declared counts**
- Location: `crates/sfmtool-kdf-format/src/read.rs` (`KdfFile::open`, which calls `expected_entries` before it checks `max_address_map_bytes`; `expected_entries`, the loop over the origin blocks). Python reaches it by opening a `sfmtool.spatial.LazyKdForest`.
- Problem: `expected_entries` inserts two names into a `HashSet` for every origin block that `metadata.json` declares, and nothing before it limits `feature_count` or compares the number of blocks with the number of entries in the archive. A small file with SIFT sources whose metadata declares 4,294,967,295 features and an `origin_block_rows` of 1, with digests that match it, passes `validate_metadata` and then asks for about 8.6 billion strings, so the process runs out of memory where it should return an error ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)). Checking `max_address_map_bytes` first is not enough by itself: its default still admits about 160 million features, which is 320 million names.
- Proposed fix: compute the number of entries the metadata implies by arithmetic and refuse a file whose archive does not hold that many before building any name. Keep the "archive entry set mismatch" message for such a file, which `missing_unexpected_and_duplicate_entries_are_rejected` asserts. Test with a declared count small enough that a build without the fix finishes.
- Effort: low.
- Risk: low.
