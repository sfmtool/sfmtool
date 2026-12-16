# Findings: fix-1214b-18-read-layout-progress

Findings made while giving `PhotographCache::read_layout` a `Progress`, on the
branch `fix-1214b-18-read-layout-progress`. The finding below is outside that
change.

## Hygiene

**The mipmap check can hash a whole original with no `Progress`**

- **Location:** `crates/sfmtool-core/src/camera/photograph_cache/files.rs`,
  `PhotographCache::check_files`, which calls `MipmapSource::check`
  (`crates/sfmtool-core/src/camera/mipmap/record.rs`); its callers are
  `read_layout` (`photograph_cache/pixels.rs`), `tier_of` and
  `unmapped_files_slot` (`files.rs`), and the build at
  `photograph_cache/build.rs:206`.
- **Problem:** when the coarsest mip level file's record does not hold the
  original's modification time (the time differs, as after a copy, or is
  `null`), or its `source` matches only up to letter case,
  `MipmapSource::check` hashes the whole original through
  `xxh128_of_file`. That read takes no `Progress`, reports no phase and cannot
  be cancelled, so `read_layout`, which takes a `Progress` since this branch,
  checks for cancellation only once the hash ends, and the hash is not inside
  its `read original` phase. For a large original this can take longer than a
  second, which
  [STANDARDS.md § "Long-running functions take a Progress"](../specs/STANDARDS.md#long-running-functions-take-a-progress)
  covers. Read from the code, not timed on a large file.
- **Proposed fix:** give `check_files` (or the hash inside
  `MipmapSource::check`) a `&Progress`, report the hash as a phase and check
  for cancellation between the 64 KiB chunks `xxh128_of_file` reads, and
  have its callers pass theirs down. `MipmapSource` keeps its hash in a `OnceLock`, so
  a cancelled hash must leave it unset rather than store an error.
- **Effort:** small to medium. **Risk:** low.
