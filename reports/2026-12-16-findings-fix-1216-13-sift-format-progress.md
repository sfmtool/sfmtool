# Findings from branch `fix-1216-13-sift-format-progress`

Findings made while giving the whole-file functions of `sfmtool-sift-format`
a `&Progress`, on branch `fix-1216-13-sift-format-progress`, outside that
change.

## Hygiene

**`verify_sift_sources` reads every `.sift` file of a `.kdf` with no `Progress`**
- Location: `crates/sfmtool-kdf-format/src/verify.rs`, `verify_sift_sources`, which calls `sfmtool_sift_format::read_sift(&sift_path, &Progress::none())` once per image the index holds; its binding `verify_sift_sources` in `crates/sfmtool-py/src/fileio/kdf.rs`.
- Problem: the function loops over every image of a capture and reads each image's whole `.sift` file, so it runs as long as the capture is large, but it takes no `Progress`, reports nothing and cannot be cancelled. `read_sift` takes a `Progress` since this branch, and the loop passes it `Progress::none()`. The hygiene audit's finding "Give whole-file I/O and the solver entry points a `&Progress`" names the format crates' `verify_*` but lists `.kdf` with none of them. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: give `verify_sift_sources` a `&Progress`, count the images it has checked, pass a silenced `Progress` to each `read_sift` and `read_sift_metadata`, and map `SiftError::Cancelled` to `KdfError::Cancelled`; give the binding `progress=None`.
- Effort: low.
- Risk: low.

**Bindings that read whole `.sift` files with `Progress::none()` and take no `progress`**
- Location: `crates/sfmtool-py/src/fileio/sift.rs`, `SiftFile.read_positions`, `read_affine_shapes`, `read_descriptors`, `read_positions_and_shapes` and `read_thumbnail` (through `PySiftFile::with_data`) and `SiftWriteQueue.submit`; `crates/sfmtool-py/src/bench/nearby.rs`, `NearbyTrackSources(...)`, which reads every image's `.sift` file in parallel; `crates/sfmtool-py/src/analysis/pick_images.rs`, `FrameFeatures.from_sift`.
- Problem: each calls `read_sift`, `read_sift_partial`, `read_sift_features`, `read_sift_positions_descriptors` or `write_sift`, which take a `Progress` since this branch, with `Progress::none()`, and takes no `progress` argument, so Ctrl+C does not stop it and a caller cannot cancel it. `NearbyTrackSources` loops over every image of a reconstruction. The module functions `read_sift`, `read_sift_partial`, `write_sift` and `verify_sift` take `progress=None` since this branch. `SiftWriteQueue.submit` runs its write as a rayon task that outlives the call, so it would carry the queue's cancellation rather than a per-call one. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: give `NearbyTrackSources` and `FrameFeatures.from_sift` `progress=None`, run through `progress::run`; give the `SiftFile` `read_*` methods `progress=None`; decide whether `SiftWriteQueue` takes a `Progress` when it is made, whose cancellation stops its pending writes.
- Effort: low to medium.
- Risk: low.

**`constellation_at_pixel` reads a `.sift` file's descriptors with no `Progress`**
- Location: `crates/sfmtool-core/src/features/kdforest/constellation.rs`, `read_sift_rows`, called by `constellation_at_pixel`, which calls `read_sift_partial(path, highest + 1, &Progress::none())`; the binding in `crates/sfmtool-py/src/spatial/constellation_query.rs`.
- Problem: the standard counts a function that calls one taking a `Progress` as above the threshold, and `read_sift_partial` takes one since this branch. `constellation_at_pixel` answers one query on one image and reads one file, so it is short in practice, and giving it a `Progress` changes its binding too. Not timed. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: either give `constellation_at_pixel` a `&Progress` and pass it down, or decide that a call that reads one `.sift` file is short, and say so in the standard's "Out of scope" paragraph.
- Effort: low.
- Risk: low.

## Spec

**python-bindings.md says no `.sift` reader raises `InvalidMetadata`**
- Location: `specs/python-bindings.md` § "Format errors", the paragraph after the verifier paragraph: "No `.sift` reader raises `InvalidMetadata`, since the readers ignore a metadata key the format does not define".
- Problem: every `.sift` reader checks `feature_options.image_to_gray` and the two readings through `read_checked_metadata` and `check_content` in `crates/sfmtool-sift-format/src/read.rs` and `write.rs`, and refuses a file that breaks those rules with `SiftError::InvalidMetadata`, as `specs/formats/sift-file-format.md` § "Implementations" says. The readers ignore an unknown key, but that is not the only thing `InvalidMetadata` reports.
- Proposed fix: say that a reader raises `InvalidMetadata` (as `OSError`) for a file whose `image_to_gray` or readings break the format's rules, and drop the claim that none does.
- Effort: low.
- Risk: low.
