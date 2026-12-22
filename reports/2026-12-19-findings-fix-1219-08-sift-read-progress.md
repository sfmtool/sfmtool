# Findings from branch `fix-1219-08-sift-read-progress`

Findings made while giving `verify_sift_sources`, the `SiftFile` reads,
`NearbyTrackSources`, `FrameFeatures.from_sift` and `constellation_at_pixel`
a `Progress`, on branch `fix-1219-08-sift-read-progress`, outside that change.

## Hygiene

**`.kdf`'s whole-file read and verifier take no `Progress`**
- Location: `crates/sfmtool-core/src/features/kdforest/persistent.rs`, `KdForest::read_kdf(path, options)`, which decodes every tree chunk and the whole descriptor corpus; `crates/sfmtool-kdf-format/src/verify.rs`, `verify_kdf(path)` and `verify_kdf_counts(path, options)`, which read and check every tree, descriptor, geometry and origin block; their bindings `read_kdf` and `verify_kdf` in `crates/sfmtool-py/src/fileio/kdf.rs`.
- Problem: each reads a whole `.kdf`, a file of a few GB for a large capture, and takes no `Progress`, so it reports nothing and cannot be cancelled. The hygiene audit's finding "Give whole-file I/O and the solver entry points a `&Progress`" lists the whole-file functions of the `.sfmr`, `.sift` and `.matches` crates and `sfmtool-colmap`, and `write_kdf` among the binding sites, but not the `.kdf` reader or verifier. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: give `read_kdf`, `verify_kdf` and `verify_kdf_counts` a `&Progress` counting the trees, or the blocks read, and returning `KdfError::Cancelled` when cancelled; give the two bindings `progress=None` run through `progress::run`.
- Effort: low to medium.
- Risk: low; the signatures change at every caller, `upgrade_kdf`'s tests and the benches among them.

**Two copies of the parallel `.sift` read behind the nearby-track sources**
- Location: `crates/sfmtool-py/src/bench/nearby.rs`, `NearbyTrackSources.__new__`, and `crates/sfm-explorer/src/bench/nearby_tracks.rs`, `read_sift`.
- Problem: both read every image's `.sift` features with `read_sift_features` in a rayon `par_iter` under a silenced `Progress`, and turn the result into `ImageKeypoints` and `ImageDescriptors`; the binding also counts the files read. The two differ in how they report a failure (the binding raises, the viewer warns and skips the sources), so a fix to one, such as the count of files read, has to be made twice. This is duplicated code rather than a breach of a standard in [STANDARDS.md](../specs/STANDARDS.md).
- Proposed fix: one function in `sfmtool_core::bench`, taking the paths and a `&Progress` and returning both columns or the first error, that the binding and the viewer call.
- Effort: low.
- Risk: low.

> _Status (2026-12-21): **Done** — `sfmtool_core::bench::read_sift_files` reads the files for both, counting them in the caller's `Progress` and returning both columns or the first failure with its path; the binding raises it, and the viewer warns and skips the sources, branch `fix-1220-14-nearby-sift-read-shared`._
