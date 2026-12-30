# Findings from reporting a failed compression as an I/O error (2026-12-29)

What the change that gave a failed compression an I/O error
(`archive-write-error-kind`) found outside its scope.

## Hygiene

**A binding that runs its call on a thread of its own panics when the thread cannot be started.**

- Location: `on_a_thread_of_its_own` in `crates/sfmtool-py/src/progress/run.rs`,
  the `scope.spawn` call.
- Problem: `Scope::spawn` panics when the operating system refuses the thread,
  as it does when memory runs out, so Python gets a `PanicException`, which is
  not an `Exception` and passes every `except Exception` of the commands. Seen on
  Windows with the process's memory limited to what it already held:
  `SfmrReconstruction.save` raised `PanicException: failed to spawn thread: Os {
  code: 1455, ... }`. With 300 KB more the same save raised the `MemoryError` of
  the failed compression. It is not caller input that causes it, so it does not
  break the letter of
  [STANDARDS.md](../specs/STANDARDS.md), but the call can report it as an error.
- Proposed fix: start the thread with `std::thread::Builder::spawn_scoped` and
  return its `std::io::Error` as the Python exception.
- Effort: small. Risk: low.

**Memory running out in a `.sift` read or write inside a save or a frame walk is still reported as another failure.**

- Location: `sift_keypoint_column` in
  `crates/sfmtool-core/src/reconstruction/data/sift_keypoints.rs` and
  `keypoints_for_save` and `save` in `conversion.rs` beside it; the
  `FrameSourceError::Extract` arm of `pick_images` in
  `crates/sfmtool-py/src/analysis/pick_images.rs`.
- Problem: a save that must read keypoints or image readings from `.sift` files
  keeps only the text of a failed read, and returns `SfmrError::InvalidFormat`.
  When that read ran out of memory, Python gets a `ValueError`, for the keypoints
  one that says to restore the `.sift` files, not the `MemoryError` that
  [python-bindings.md](../specs/python-bindings.md#format-errors) gives for
  memory running out in a save. `pick_images` raises `OSError` for every
  `Extract` error, a `.sift` write that ran out of memory included. Found by
  reading the code, not confirmed by running.
- Proposed fix: carry the error of the read, or its kind, in
  `SiftKeypointFill::Unavailable` and `ImageReadingsError`, and return an `Io`
  error for `OutOfMemory`; map `Extract` through the format error's fault.
- Effort: small to medium. Risk: low.

**`sfm sift --extract` stops with a traceback when a `.sift` file cannot be written.**

- Location: the `--extract` branch of `sift` in
  `src/sfmtool/_commands/sift.py`, whose handler catches only
  `SiftExtractionError`, and `image_files_to_sift_files` in
  `src/sfmtool/sift/extract.py`.
- Problem: `SiftWriteQueue` raises `OSError` (`MemoryError` when memory ran out)
  for a failed write, and neither function turns it into a command error, so a
  full disk shows a traceback. Seen by replacing the queue with one whose
  `submit` raises `OSError`: the command let the `OSError` through. The `ValueError`
  that a failed compression raised before this change was not caught either.
- Proposed fix: catch `OSError` and `MemoryError` beside `SiftExtractionError` in
  the command, as `sfm pick-images` does for the same extraction, with a test.
- Effort: small. Risk: low.
