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
