# Findings from fix-1220-33-pick-images-test-waits

Found while giving the waits in `pick_images/source/tests.rs` a time limit.

## Hygiene

### The `pick_images` tests that use `SynthSource` wait on a worker pool with no time limit

`SynthSource` in
`crates/sfmtool-core/src/analysis/pick_images/tests/capture.rs` runs its frames
on a real `WorkerPool`: its `wait` calls `WorkerPool::wait`, its `finish` calls
`WorkerPool::finish`, and dropping it joins the workers. None of the tests that
use it, in `pick_images/tests.rs`, `tests/density.rs` and `tests/pilot.rs`, sets
a time limit. If a change made the pool stop answering, these tests would hang
until the CI job's own timeout instead of failing with a message. This was read
from the code, not reproduced.

**Proposed fix:** give these waits a time limit whose failure names the call, as
`TimedSource` in `pick_images/source/tests.rs` does. `SynthSource` borrows
the cancel flag, so it would first have to hold an `Arc<AtomicBool>` to be
moved to a thread of its own. No case or
assertion changes.
