# Findings: fix-1220-18-kdforest-input-errors

Findings made while making `KdForest` return an error for input it cannot
use, on branch `fix-1220-18-kdforest-input-errors`, outside that change. Both
were found by reading the code, not by running it.

## Hygiene

**Give `query_workers` an upper limit**
- Location: `crates/sfmtool-kdf-format/src/read.rs` (`KdfFile::open`, which refuses only 0, and the function that builds a `Corpus`); `crates/sfmtool-core/src/features/kdforest/persistent.rs` (`LazyKdForest::open`). Python passes it through `sfmtool.spatial.LazyKdForest` and `sfmtool.matching.background_floor_clusters_kdf`.
- Problem: `KdfOpenOptions::query_workers` has no upper limit. On Windows, opening a file reopens it once per worker for each corpus it holds (`independent_read_handle`), and on every platform `LazyKdForest::open` asks rayon for a pool of that many threads, which rayon itself limits only to 65,535. A count given by mistake therefore opens that many handles and starts up to that many threads, or fails with an operating-system error that does not name the argument, instead of being refused ([Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics) asks for an error that names it).
- Proposed fix: a documented maximum next to the check for 0 in `KdfFile::open`, with an error naming `query_workers`, and a test one above the maximum. Work out what a test allocates before running it.
- Effort: small.
- Risk: low — the default is 1.

**Let a cancel stop the constellation query's RANSAC loop**
- Location: `crates/sfmtool-core/src/features/kdforest/constellation.rs` (`fit_affine_ransac`, and the loop over candidate images that calls it).
- Problem: `ConstellationParams::iterations` has no upper limit, and `fit_affine_ransac` runs all of them without reading the cancel flag; the flag is read only between candidate images. A large `iterations`, which Python can pass to `constellation_query`, `constellation_at_pixel` and `sfmtool.bench.search_descriptors` (which takes no `progress`), runs for as long as it takes on one image, and neither a cancelled `progress` nor Ctrl+C stops it ([Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress)).
- Proposed fix: pass the fit's `Progress` to `fit_affine_ransac` and check it for a cancel once every few hundred iterations, and refuse an `iterations` above a documented maximum, which also covers `search_descriptors`.
- Effort: small.
- Risk: low — the default is 200 iterations, and the check draws nothing from the RNG, so results do not change.
