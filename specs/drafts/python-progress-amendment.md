# Progress in Python: one binding of the whole `Progress`

**Status:** Draft. Proposes a Python binding of the Rust `Progress` type that
carries everything the Rust type carries, and a migration that ends with it as
the only way a binding takes progress. The rule it follows is that Python
does what Rust does. Decided by the maintainer: `on_event` receives every
event as a Rust sink would, from whichever thread reports or waits, and the
collector keeps what the viewer's collector keeps, counts included; a kernel
that reports counts out of order is fixed in Rust; `Event` is a pyo3 complex
enum; the pilot vote's live message and the end report's pilot line both
stay; detail is set by whoever builds the `Progress`; a cancelled `Progress`
is not reused; a short call runs on the calling thread; and event names take
the event's lifetime rather than living for the process; and the photograph
reads run on the calling thread when the cache answers them from what it
holds. The design is otherwise not decided. Steps 1
to 5 of the [steps](#steps) are built: event names take the event's lifetime
([§ "Names that live as long as the event"](#names-that-live-as-long-as-the-event)),
and the type itself, `sfmtool.progress`, is described in the standing spec
[python-progress.md](../python-progress.md), with the choices made while
building it in [§ "Decided while building the type"](#decided-while-building-the-type);
`pick_images` takes it, with the choices made while building that in
[§ "Decided while building `pick_images`"](#decided-while-building-pick_images);
and so do the bindings that already ran Ctrl+C, with the choices made while
building them in [§ "Decided while building step 4"](#decided-while-building-step-4),
and the patch kernels, whose core functions lost their `done` counters, with
the choices made while building them in
[§ "Decided while building step 5"](#decided-while-building-step-5).
The first part of step 6 is built too: the last bindings that took a
`ProgressCounter` or `record_phases` take it, `ProgressCounter` and
`PhaseRecord` are gone, and the standing specs say so, with the choices made
in [§ "Decided while building step 6"](#decided-while-building-step-6).
What is left is the Python pipeline functions whose `progress` is a print
function, and then this draft's retirement.
Amends
[python-progress.md](../python-progress.md),
[gui/operation-progress.md § "Through the Python bindings"](../gui/operation-progress.md#through-the-python-bindings),
[python-bindings.md](../python-bindings.md) (the root names, the phase
record and [§ "Signal handlers during a run"](../python-bindings.md#signal-handlers-during-a-run)),
and [STANDARDS.md § "Long-running functions take a Progress"](../STANDARDS.md#long-running-functions-take-a-progress).

## Purpose

A long computation in the Rust core takes a `Progress`
([`crates/sfmtool-progress/src/lib.rs`](../../crates/sfmtool-progress/src/lib.rs)),
through which it reports which stage it is in and what each stage cost
(phases), remarks worth keeping (messages), what it is doing now (status),
how far along it is (counts and fractions), and named numbers it reached
(values), and through which its caller stops it (cancellation). The viewer
reads all of that. A Python caller reads almost none of it: each binding
writes its own sink that keeps one number, and the rest is dropped.

This draft proposes a Python class `Progress` that a Python caller makes,
passes to any binding that takes progress, and reads while the call runs and
after it: every event the Rust side emits, in order, delivered to a Python
function on the thread that called the binding; the latest count and status,
the greatest fraction and the latest values, readable from any thread; the
phases with their times; a
switch for detailed phases; and a cancel flag. Python code can also report
into it, and pass a phase or a split of it to a binding so that the binding's
events nest under Python's own.

The motivating case is `sfm pick-images`. Its walk runs a pilot focal vote
before the walk proper, for each sequence given no camera, and the vote
decides whether the walk's local density term is on. Today the
command learns the vote's result only from the report the walk returns at
the end, so a user watching a long run sees nothing about it until the run
is over. With this binding the walk reports the vote's result as a message
when the vote finishes, and the command prints it then.

## What Python has today

Verified against the tree at `8b3ab5e2`.

**`ProgressCounter`**
(`crates/sfmtool-py/src/py_progress.rs`, removed in step 6)
is an `Arc<AtomicUsize>` with a `value` getter and `reset()`. It is
registered at the root of `sfmtool._sfmtool`, and `sfmtool/__init__.py`
re-exports it as one of the package root's three names. A binding that takes
one keeps one number in it, chosen by the binding: `pick_images` keeps the
`Count` whose unit is `"frames"`
([`crates/sfmtool-py/src/analysis/pick_images.rs`](../../crates/sfmtool-py/src/analysis/pick_images.rs)),
the `PhotographCache` reads keep the value `mipmaps_made`
([`crates/sfmtool-py/src/photographs.rs`](../../crates/sfmtool-py/src/photographs.rs)),
`refine_normals`, `SfmrReconstruction.save` and `find_image_file_hashes`
keep the largest `Count` seen, the patch kernels read a `done` atomic their core function bumps (below),
and the rest keep the latest `Count` of whatever unit. Phases, messages,
statuses, totals, units, fractions and every other value are dropped. A
Python caller that prints a percentage has to know the total itself, which
is why `_poll_progress` in
[`src/sfmtool/_progress.py`](../../src/sfmtool/_progress.py) takes a
`total` argument and always prints the unit "patches".

**`PhaseRecord`**
(`crates/sfmtool-py/src/phase_record.rs`, removed in step 6)
wraps `sfmtool_progress::PhaseLog`. Three bench bindings,
`grown_plane_normal` ([`bench/normal.rs`](../../crates/sfmtool-py/src/bench/normal.rs)),
`pairwise_flow_normal` and `masked_plane_normal`, take `record_phases=True`,
run with a detailed `Progress` into a `PhaseRecord`, and put its list of
phase dicts in their report under `phases`. The phases are read after the
call, never during it.

**Signal handling** is done three ways, all through `SignalWatch`
(`crates/sfmtool-py/src/signals.rs`, removed in step 4):

- From the sink, on every event: `pick_images`, `upgrade_workspace`, and
  `signals::run_with_progress`, which `DemoScene`'s three methods,
  `read_texel_agreement`, `render_patch_surfaces`, `to_patch_surfaces` and
  `drop_patch_surfaces` use. Each event takes the GIL. CPython runs signal
  handlers only on the main thread (`PyErr_CheckSignals` does nothing on any
  other thread), so an event reported from a rayon worker takes the GIL and
  runs no handler.
- From a loop on the calling thread every 50 ms while the run goes on a
  scoped thread of its own: `refine_normals`
  ([`bench/refine_normals.rs`](../../crates/sfmtool-py/src/bench/refine_normals.rs)),
  and `run_watched` in `photographs.rs`, which the four `PhotographCache`
  reads and builds, `check_mipmaps`, `prune_mipmaps` and
  `ImagePyramidSet.read` use. These two loops are the same code written
  twice.
- Not at all: every other binding. Ctrl+C during one reaches Python when it
  returns.

[python-bindings.md § "Signal handlers during a run"](../python-bindings.md#signal-handlers-during-a-run)
names only `pick_images` and `refine_normals`.

**A second channel in core.** Eight public `sfmtool-core` functions take a
`done: Option<&AtomicUsize>` (or `patches_done`) beside their `&Progress`, for
the bindings' counters: `refine_cluster_patches`,
`refine_cluster_patches_borrowed`, `localize_patch_cloud_keypoints`,
`validate_patch_cloud_member_coherence`, `read_cloud_observations`,
`read_reconstruction_texel_agreement`, `render_patch_cloud_bitmaps` and
`select_patch_cloud_views`. `PatchCounter` in
[`crates/sfmtool-core/src/patch/mod.rs`](../../crates/sfmtool-core/src/patch/mod.rs)
bumps the atomic and reports a `patches` count to the `Progress` about every
1% of the batch. The bindings of six of them pass `&Progress::none()` and read
only the atomic, so those runs cannot be cancelled. That is a second progress
interface, which
[STANDARDS.md § "One interface, no progress variants"](../STANDARDS.md#one-interface-no-progress-variants)
rules out. `refine_keypoints` bumps a counter of its own in the binding.

**Python's own progress parameters.** `sfmtool._embed_patches.embed_patches`
takes `progress`, a print function such as `click.echo`, and
`sfm render-patches` passes a `_progress(name, n, path)` function to its
renderer. These are a third kind of thing called `progress`.

### The bindings that take a `ProgressCounter`

27 entry points in 15 files under `crates/sfmtool-py/src/` take
`progress: Option<ProgressCounter>`:

| File | Entry points | Kept today | Ctrl+C |
|------|--------------|------------|--------|
| `analysis/pick_images.rs` | `pick_images` | `Count` of `"frames"` | per event |
| `bench/refine_normals.rs` | `refine_normals` | largest `Count` | 50 ms loop |
| `matching/cluster.rs` | `refine_cluster_patches` | core's `done` atomic | none |
| `patches/localize_keypoints.rs` | `PatchCloud.localize_keypoints` | core's `done` atomic | none |
| `patches/member_coherence.rs` | `validate_member_coherence` | core's `done` atomic | none |
| `patches/refine_keypoints.rs` | `refine_keypoints` | its own atomic | none |
| `patches/render_bitmaps.rs` | `render_bitmaps`, `read_observations` | core's `done` atomic | none |
| `patches/select_views.rs` | `select_views` | core's `done` atomic | none |
| `patches/views.rs` | `ImagePyramidSet.read` | `mipmaps_made` | 50 ms loop |
| `photographs.rs` | `PhotographCache.read_level`, `read_tile`, `read_region`, `build_mipmaps`; `check_mipmaps`, `prune_mipmaps` | `mipmaps_made`, or the latest `Count` | 50 ms loop |
| `reconstruction/demo_scene.rs` | `DemoScene.render`, `reconstruction`, `write_workspace` | latest `Count` | per event |
| `reconstruction/read_texel_agreement.rs` | `read_texel_agreement` | latest `Count` | per event |
| `reconstruction/render_patch_surfaces.rs` | `render_patch_surfaces` | latest `Count` | per event |
| `reconstruction/sfmr_reconstruction.rs` | `SfmrReconstruction.save`, `find_image_file_hashes`, `to_patch_surfaces`, `drop_patch_surfaces` | latest or largest `Count` | per event for the last two, none for the first two |
| `workspace.rs` | `NamedImageLists.resolve`, `upgrade_workspace` | latest `Count` | per event for the second, none for the first |

The Python callers are `sfm pick-images`
([`_commands/pick_images.py`](../../src/sfmtool/_commands/pick_images.py)
and `echo_frames_read` in [`_pick_images.py`](../../src/sfmtool/_pick_images.py)),
`sfm ws` ([`_commands/ws.py`](../../src/sfmtool/_commands/ws.py)),
and the users of `_poll_progress`: `_cluster_patches.py`, `_embed_patches.py`,
`xform/_patch_surfaces.py` and `xform/_refine_normals.py`. Thirteen test
modules make a `ProgressCounter`.

Beyond these, 44 calls in 30 files of `crates/sfmtool-py/src/` pass
`&Progress::none()`; some of them, such as `bundle_adjust`, run long enough
that STANDARDS asks for a way to pass progress in. Three bindings in
`bench/patch_file.rs` and `sift/files.rs` run with a sink that keeps the text
of each warning `Message` and raise each text as a Python `UserWarning` after
the call. They are not part of the migration: the warnings are part of what
they report to their caller.


## The Python interface

*Built* (step 2), and described in the standing spec
[python-progress.md](../python-progress.md): `sfmtool.progress` with
`Progress`, `Phase`, `Event`, `Collected`, `Count`, `StageCount` and
`LoggedPhase`; delivery to `on_event` through a queue the calling thread
drains; the collector; detail set by whoever builds the `Progress`; the phase
log; cancellation and Ctrl+C; reporting from Python and passing a phase or a
split of it to a binding; and what is not bound. What remains of this section
is what the later steps change:

- `ProgressCounter` leaves the root at the end of the migration, which changes
  `tests/test_lazy_loading.py`'s list of root names.
- The existing internal module `sfmtool._progress` keeps only what the command
  line needs to print events (below); its `_poll_progress` and
  `_progress_poll_loop` go.
- `record_phases=True` is replaced by `progress=Progress(detailed=True)`: a
  caller that wants the phases of `grown_plane_normal` passes one and reads
  `progress.collected().phases()` afterwards.
- How a user of the command line asks for detail is outside this draft, and is
  decided by the first command that wants it. One shape that matches the
  viewer's single switch is a global `sfm` option that each command passes into
  the `Progress` it builds.

### Decided while building the type

Where this draft was silent or its text did not fit the code, step 2 chose what
is closest to "Python does what Rust does":

1. **The live state is one type, shared with the viewer.** The draft had the
   Python collector keep counts "exactly as the viewer's collector does". To
   keep them exactly so, rather than in a second copy, the viewer's handling of
   the status, the counts and the fraction moved into `sfmtool-progress` as
   `LiveState`, with `Count` and `StageCount`
   ([live_state.rs](../../crates/sfmtool-progress/src/live_state.rs)), and the
   viewer's collector and the Python one both feed it. It names a stage by a
   run number it gives each phase entered, where the viewer named it by the
   phase's transcript row; the readings are the same.
   [`live_state_readings.json`](../../crates/sfmtool-progress/src/live_state_readings.json)
   holds a sequence of steps and what a collector reads after each, and the
   viewer's collector test and the Python test both run it, so the comparison
   the step asked for holds whichever side changes.
2. **`Progress::enter_detail` beside `enter`.** The draft named only `enter`.
   A Python `detail_phase` opens through `enter_detail`, as `detail_phase`
   opens through it in Rust, so whether it records is decided in Rust.
3. **A `Phase` is usable only inside its `with` block.** Its `Enter` is
   reported when the block is entered, as the draft says, so until then it has
   no position. Reporting through it, passing it to a binding, making a child
   of it, `note`, `abandon` and `is_recording` raise `RuntimeError` outside the
   block, as do entering it twice and leaving it twice or before entering it. A
   child made inside the block keeps working after it, as a Rust child of a
   `Phase` guard outlives the guard.
4. **A `Phase` dropped while open is abandoned**, with no `Leave`. Python
   drops an object when the garbage collector gets to it, and a `Leave`
   reported then would call `on_event` at an arbitrary point; the `with` block
   is Python's deterministic close.
5. **A tapped child's events go only to its function**, not to the operation's
   collector or handler, since Rust's `tapped` replaces the sink; the collector
   sees what the function forwards.
6. **A call with a cancelled `Progress` does not run.** `run` raises
   `InterruptedError` before calling anything, rather than leaving the refusal
   to whether the kernel checks the flag.
7. **After `on_event` raises during a call, nothing more is delivered** for that
   call; the exception is the call's, as the draft says. An exception it raises
   for an event Python reported is raised from the reporting method and does
   not set the cancel flag, since the caller's own code is the one interrupted.
8. **A call under a `silenced` `Progress` answers Ctrl+C as one given no
   `Progress` does.** Its Rust `Progress` has no sink, as in Rust, so `run`
   runs the call under the sink it makes for `progress=None`, which runs the
   signal handlers at each event from the calling thread and keeps nothing,
   with the operation's cancel flag. This follows what the draft settled
   and [python-progress.md § "Cancellation and Ctrl+C"](../python-progress.md#cancellation-and-ctrlc)
   states, that every binding that takes `progress` runs the handlers
   with or without a `Progress`: the signal check is the binding's, not a
   report.
9. **The watch argument is `Watch::AtEvents` or `Watch::Polled`**, the second
   for the bindings in § "Which calls run on a thread of their own".
10. **`Collected.values()` lists the names in the order first reported.**
11. **The test-support binding is `sfmtool.progress._replay`**, internal and in
    the `progress` submodule beside `run`, which it exists to exercise: no
    submodule of the extension held test support, and a module of its own for
    one internal function would be a public name for nothing.

### Example: `sfm pick-images`

*Built* (step 3), as below but where
[§ "Decided while building `pick_images`"](#decided-while-building-pick_images)
says otherwise; the command's behaviour is described in
[cli/image-feature/pick-images-command.md § Extraction](../cli/image-feature/pick-images-command.md#extraction)
and the walk's in
[core/analysis/pick-images.md § The pilot vote](../core/analysis/pick-images.md#the-pilot-vote).

The walk opens a phase `pilot vote` for each sequence it votes on and, when
the vote finishes, emits an info message saying what it found (§ "Steps",
step 3, adds both to core). The message is worded in Rust and printed while
the run goes; the end report keeps its own pilot line, worded in Python by
[`src/sfmtool/_pick_images_report.py`](../../src/sfmtool/_pick_images_report.py)
from the report the walk returns. Both stay: the message says what happened
when it happened, and the end report is the summary of the whole run. The
command prints messages as they arrive and the frames read every 10 seconds:

```python
from sfmtool.analysis import pick_images as walk
from sfmtool.progress import Event, Progress

last = 0.0

def show(event):
    global last
    match event:
        case Event.Message(level="warn", text=text):
            click.echo(f"  warning: {text}")
        case Event.Message(text=text):
            click.echo(f"  {text}")
        case Event.Count(done=done, unit="frames") if time.monotonic() - last > 10:
            last = time.monotonic()
            click.echo(f"  ... {done} frames read so far")

progress = Progress(on_event=show, detailed=timings)
report = walk(capture, progress=progress, **source, **options)
if timings:
    for phase in progress.collected().phases():
        click.echo(f"  {'  ' * phase.depth}{phase.name}: {phase.duration_s:.2f} s")
```

The line printed when the vote finishes reads like
`pilot vote: pinhole camera, focal 1222.3 px, pool spread 0.124, from 30 frames`.
`echo_frames_read` and its thread go. The handler reads the frames count
from the `frames` count events themselves, which is how a caller keeps the
counts of one unit. The walk reports no other count to its caller (its
`count` of frames read is in
[`frames.rs`](../../crates/sfmtool-core/src/analysis/pick_images/frames.rs);
its extraction workers report under `Progress::none()` with the pool's stop
flag, in
[`source.rs`](../../crates/sfmtool-core/src/analysis/pick_images/source.rs)),
so a background thread reading `progress.collected().count()` would see
the same number.

### Decided while building `pick_images`

Step 3 chose, where the example above was silent or did not fit, what is
closest to "Python does what Rust does":

1. **The message names its sequence.** With several sequences the example's
   `pilot vote: ...` would not say which sequence voted. Rust names a
   sequence in its errors by its first pattern, which is also the name the
   command prints for a sequence of single images, so the message reads
   `pilot vote on frames/walk1_%04d.jpg: ...`. It is worded for each outcome
   and ends with whether the local density term measures with the camera, or
   why not, as the report's outcome does: `...; the local density term
   measures with it`, `...; the pool spread is above 0.35, so the local
   density term is off`, `no consensus from 8 frames (1 pooled vote), so
   ...`, `the pilot walk chose 2 frames, and a vote needs at least 3, so ...`.
   The words are made by `vote_message` in `pilot.rs`, which the core tests
   check for each outcome.
2. **The phase holds the whole pilot**, its walk and its vote, and the
   message is emitted inside it, as it closes, so the phase log keeps the
   message under the phase and the frames the pilot walk reads are counted
   inside it.
3. **`Watch::AtEvents`**, as the example's binding code has it. The walk
   reports from the thread it runs on, after each wait and each pair and every
   50 ms of a wait on the extraction workers, which report nothing to it, so
   its events can run the signal handlers as `SignalWatch` did from the sink.
   With an `on_event` handler, as the command passes, the walk runs on a
   thread of its own and the calling thread runs the handlers every 50 ms.
4. **The frames line keeps today's rate.** The example prints at a `frames`
   count more than 10 seconds after the last line, starting from 0, so it
   would print at the first count. The command printed its first line 10
   seconds into the walk and one every 10 seconds after, from a thread of its
   own. The handler, `walk_event_echo` in `_pick_images.py`, prints at the
   first event of any kind after each 10 seconds from when the walk starts,
   with the latest `frames` count: counts come only after a wait, while the
   walk reports the value `source_frames_ended` every 50 ms during one, so
   the line still comes about every 10 seconds while the workers extract. The
   handler is a function of its own, given the clock, so its rate is tested
   without waiting.
5. **No `detailed` and no phase timings in the command.** The example passes
   `detailed=timings`; the command has no option asking for them, and
   § "The Python interface" leaves how a user asks for detail to the first
   command that wants it. The handler ignores the phases.

## The Rust side

### How a binding takes it

*Built* (step 2): `progress::run` in
[`crates/sfmtool-py/src/progress/run.rs`](../../crates/sfmtool-py/src/progress/run.rs),
described in [python-progress.md § "How a binding takes it"](../python-progress.md#how-a-binding-takes-it).
A binding declares `progress: Option<PyRef<'_, PyProgress>>` with the default
`None` and runs its core call through it:

```rust
let report = crate::progress::run(py, progress.as_deref(), Watch::AtEvents, |progress| {
    core_pick_images(&sequences, &mut *source, &options, progress)
})?;   // PyResult<Result<T, E>>: the signal's or handler's exception, else the run's result
let report = report.map_err(pick_images_err)?;
```

`run` is the one copy of the wait loop; `run_with_progress`, `run_watched`,
the loop in `refine_normals` and `SignalWatch` used from a sink go as the
bindings move onto it, in steps 3 to 6 (§ "Steps").

### Which calls run on a thread of their own

`run` starts a thread only when the call has something to deliver while it
runs: when the `Progress` has a handler, or when the binding passes
`Watch::Polled`. These are the bindings that will pass `Watch::Polled`, the
ones that answer Ctrl+C within 50 ms today, through `refine_normals`' loop or
`run_watched` (`refine_normals`; `PhotographCache.build_mipmaps`;
`check_mipmaps`, `prune_mipmaps`; `ImagePyramidSet.read`), but for the
photograph reads `read_level`, `read_tile` and `read_region`, which run on the
calling thread when the cache answers them from what it holds and pass
`Watch::Polled` otherwise (§ "Decided while building step 4", 1), and the
patch kernels that gain Ctrl+C in step 5
(`refine_cluster_patches`, `localize_keypoints`,
`validate_member_coherence`, `refine_keypoints`, `render_bitmaps`,
`read_observations`, `select_views`). Their work runs on the rayon pool, so
no event they report comes from the main thread, where alone CPython runs
signal handlers.

Every other call runs on the calling thread with the GIL released, with
`progress=None` or with a `Progress` that has no handler, and its sink runs the
signal handlers at each event reported from the calling thread. So every call
that answers Ctrl+C with `progress=None` today still does: `pick_images`,
`upgrade_workspace`, `DemoScene`'s three methods, `read_texel_agreement`,
`render_patch_surfaces`, `to_patch_surfaces` and `drop_patch_surfaces` check
at each event from the calling thread, and the calls in the list above get
their thread whether or not a `Progress` is given.
`SfmrReconstruction.save`, `find_image_file_hashes` and
`NamedImageLists.resolve` answer Ctrl+C at events from the calling thread,
which none of them does today.

A call that runs on the calling thread and is given a handler later, by a
caller that passes a `Progress` with `on_event`, pays for the thread; that
caller asked for live delivery. What the thread costs, about 70 µs, is in
[python-progress.md § "Cost"](../python-progress.md#cost).

### What `sfmtool-progress` gains

*Built* (step 2), and described in
[gui/operation-progress.md § "The parameter"](../gui/operation-progress.md#the-parameter):
`Position`, `Progress::position` and `Progress::at`; `split_weights`, with
`split` written over the same normalisation; `Progress::enter` and
`enter_detail`, returning an `OpenPhase` that borrows nothing, with
`OpenPhase::position` and `leave`, and `Phase`'s `Drop` written over it; and,
beyond what this section proposed, `LiveState` with `Count` and `StageCount`
(§ "Decided while building the type", 1 and 2).

### Names that live as long as the event

*Built* (step 1), and described in
[gui/operation-progress.md § "The parameter"](../gui/operation-progress.md#the-parameter).
`Event`'s names have the event's lifetime, as the message text has: an
`Enter`'s and a `Leave`'s `phase`, a `Count`'s `unit` and a `Value`'s `name`
are `&'a str`. `Progress::phase` and `detail_phase` take `name: &'a str`, the
lifetime of the `Progress`'s sink, since the `Phase` guard holds the name until
it drops; `count` and `value` take a `&str` that lives for the call. A kernel
passes string literals and was unchanged. A Python string is not `'static`, and
keeping each name Python gives for the life of the process would have tied it
to the process rather than to the `Progress` it was reported through; a name
from Python lives as long as the call that reports it, or as long as the
Python `Phase` that holds it.

A sink that keeps a name past the call copies it, as it copies the text. These
are the sinks that keep one:

- `sfmtool_progress::PhaseLog`
  ([`phase_log.rs`](../../crates/sfmtool-progress/src/phase_log.rs)):
  `LoggedPhase::name` is a `String`, one copy per phase entered.
  `PhaseRecord::to_list` in `sfmtool-py` and the tests in
  `crates/sfmtool-core/src/bench/tests/reference_view.rs` read it.
- The viewer's collector
  ([`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs)):
  `Detail::Phase`'s `name` and `Count`'s `unit` are `String`s, and its `enter`
  and `leave` take `&str`. Its folds are a map from the enclosing row to a map
  from name to row, so a phase entered again finds its row without copying its
  name: a name is copied once per phase entered, for the transcript, and twice
  more the first time a folded row is claimed. A unit is copied twice per
  count, for the newest count and the stage's count.
- The race of two bundle adjustments
  ([`crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs`](../../crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs)):
  its `Held` events, which hold a solve's events back before forwarding
  them, keep the phase, unit and value names as `String`s.
- The crate's own tests and doc tests, and the test sinks in `sfmtool-core`
  and `sfm-explorer` that kept a name: each keeps a `String` or compares the
  name inside the sink.

A sink that only matches a name against a literal (`phase: "render"`,
`name: COARSEST_PUBLISHED`) or reads it during the call, as most do, is
unchanged, and copies nothing.

### Counts reported out of order

The collector keeps the latest count and the greatest fraction
([python-progress.md § "What the collector keeps"](../python-progress.md#what-the-collector-keeps)).
A kernel that reports its counts out of order is fixed in Rust, where the
counts are made, rather than by a collector that guesses which count is
current. `PatchCounter` already orders its reports, holding a mutex while it
reports and dropping a count lower than one already reported.
`refine_normals`' core loop
([`crates/sfmtool-core/src/bench/refine_normals.rs`](../../crates/sfmtool-core/src/bench/refine_normals.rs))
reports from rayon workers with no such ordering, which is why its binding
keeps the largest count today; it changes to report as `PatchCounter` does,
in step 4.

## Why one class rather than a counter and a record

[STANDARDS.md § "One interface, no progress variants"](../STANDARDS.md#one-interface-no-progress-variants)
says a caller that wants no reporting passes nothing, and that there is one
interface rather than a variant per kind of reporting. Today a Python caller
chooses between a `ProgressCounter` for a count, `record_phases=True` for
phases, and nothing for everything else; and core carries a `done` atomic
beside its `Progress` for the counter's sake. `progress=None` is the Python
spelling of `&Progress::none()`, so a binding's `progress=None` default is the
one interface, not a second. The reasons for the type's own shape (no Python
call from the sink, delivery on the calling thread, each method calling Rust)
are in [python-progress.md](../python-progress.md#why-it-is-shaped-this-way).

## Migration to one type

When it is finished, `ProgressCounter`, `PhaseRecord`, `SignalWatch`,
`signals::run_with_progress`, `photographs.rs`'s `run_watched`,
`refine_normals`' own wait loop, `record_phases=`, the core `done`
parameters and `PatchCounter`'s atomic, `_poll_progress`, `echo_frames_read`
and `ws.py`'s `_echo_progress` are gone, and every binding in the table above
takes a `Progress`.

- **The 27 entry points in 15 files** change `progress: Option<ProgressCounter>`
  to `Option<PyRef<PyProgress>>` and run through `progress::run`.
- **The eight core functions** with a `done` parameter lose it, and
  `PatchCounter` reports only to the `Progress`. Their six bindings that pass
  `&Progress::none()` pass the run's `Progress` instead, which makes those
  runs cancellable and gives them Ctrl+C. `refine_keypoints` loses its own
  counter and its core call reports a count.
- **The three `record_phases` bindings** (`grown_plane_normal`,
  `pairwise_flow_normal`, `masked_plane_normal`) take `progress=` instead, and
  their reports lose `phases`. Their callers change: two tests in
  `tests/rust_bindings/bench/test_bench_normal_rust_bindings.py` and
  `scripts/track_at_pixel/normal_sources/grid_plane_detail.py`.
- **The Python callers** listed above, and the thirteen test modules that
  make a `ProgressCounter`, change to a `Progress`.
- **The Python pipeline functions whose `progress` is a print function**
  (`_embed_patches.embed_patches`, the renderer `sfm render-patches` calls)
  take a `Progress` and report through it, and their commands print events.
- **The 44 calls that pass `&Progress::none()`** are out of this migration's
  scope except where a row above already covers them; a binding of a long
  function among them gains `progress=None` as STANDARDS asks, each in its
  own change.

## What the standing specs say after

**python-progress.md** loses its sentence that no binding takes a `Progress`,
and its § "How a binding takes it" names the bindings that pass
`Watch::Polled`.

**STANDARDS.md § "Long-running functions take a Progress"**, its last
bullet:

> - A Python-facing binding of such a function that takes no `progress`
>   argument: a `sfmtool.progress.Progress`, default `None`, that the
>   binding runs the function under through `progress::run` in
>   `crates/sfmtool-py/src/progress/run.rs`.

and § "One interface, no progress variants" gains: a core function takes no
counter, flag or callback beside its `&Progress`, and a binding takes no
`record_phases` or counter argument beside `progress`.

**python-bindings.md**: the root table loses `ProgressCounter`; the
`PhaseRecord` paragraph goes, leaving the sentence that points at the
`progress` submodule; § "Signal handlers during a run" says every binding that
takes `progress` runs the handlers through `progress::run`: every 50 ms from
the calling thread for a call that runs on a thread of its own, and at each
event reported from the calling thread for the rest; bindings that take no
`progress` do not run them.

**gui/operation-progress.md § "Through the Python bindings"** loses its
paragraph on the bindings that write their own sinks. (Its non-goal *A
Python-visible sink* went with step 2, which built one.)

**cli/image-feature/pick-images-command.md** and
**core/analysis/pick-images.md** describe the `pilot vote` phase, its
message, and the binding's `progress` (done in step 3).

## Steps

Each step is one pull request, and each leaves the tree consistent.

1. **Names that live as long as the event.** `sfmtool-progress`'s `Event`
   names become `&'a str`, `Progress::phase` and `detail_phase` take a
   `&'a str` and `count` and `value` a `&str`, `LoggedPhase::name` becomes a
   `String`, and the sinks that keep a name copy it (§ "Names that live as
   long as the event"). No Python change. *Built.*
2. **The type.** `sfmtool-progress` gains `Position`, `split_weights` and
   `OpenPhase`. `sfmtool-py` gains `progress.rs` with `PyProgress`, `Phase`,
   `Event`, `Collected`, `Count`, `StageCount`, `LoggedPhase` and `run`, the
   `sfmtool.progress` module, its registration test, its row in
   python-bindings.md, and tests of delivery order, the thread `on_event`
   runs on, `Collected.count()`, `counts()` and `fraction()` against the
   viewer collector's readings of the same events, that one `Collected`
   holds one moment while a call runs, nesting
   through `split` and `phase`, `detailed`, the phase log, `cancel`, an
   exception from `on_event`, and Ctrl+C (through `signal.raise_signal` on
   the main thread). One test
   measures event throughput through the queue against a no-op sink, and one
   measures the time `run` adds to a call that returns at once, on the
   calling thread and on a scoped thread. No binding takes it yet;
   `ProgressCounter` stays. *Built*, with `LiveState` and `enter_detail`
   beside what it lists (§ "Decided while building the type"); the signal is
   raised from a helper thread, and its handler runs on the main thread,
   where the call was made.
3. **`pick_images`, the first user.** The core walk opens `pilot vote` and
   emits the vote's message; the binding takes a `Progress`; `sfm
   pick-images` prints events as they arrive. `ProgressCounter` leaves
   `pick_images` only. *Built*, as
   [§ "Decided while building `pick_images`"](#decided-while-building-pick_images)
   says.
4. **The bindings that already run Ctrl+C**, one PR: `refine_normals`, whose
   core loop orders its counts as `PatchCounter` does, the photograph cache,
   `upgrade_workspace` and the `run_with_progress` users. `SignalWatch`,
   `run_with_progress` and `run_watched` go. *Built*, as
   [§ "Decided while building step 4"](#decided-while-building-step-4) says.
5. **The patch kernels and their core `done` parameters**, one PR:
   `refine_cluster_patches`, `localize_keypoints`, `validate_member_coherence`,
   `refine_keypoints`, `render_bitmaps`, `read_observations`, `select_views`,
   and `PatchCounter`'s atomic. `_poll_progress` goes. *Built*, as
   [§ "Decided while building step 5"](#decided-while-building-step-5) says.
6. **The rest and the removals**: `save`, `find_image_file_hashes`,
   `NamedImageLists.resolve`, the three `record_phases` bindings, the Python
   pipeline functions with a print-function `progress`, then
   `ProgressCounter` and `PhaseRecord` themselves, and the standing specs
   rewritten as § "What the standing specs say after" says. Split in two
   PRs. The first, *built*, is the bindings, the removals and the standing
   specs, as [§ "Decided while building step 6"](#decided-while-building-step-6)
   says. The second is the Python pipeline functions, after which this draft
   is retired into the standing specs.

## Decided while building step 4

Step 4 chose, where the draft was silent, did not fit the code or left a
question open, what is closest to "Python does what Rust does":

1. **A photograph read runs on the calling thread when the cache answers
   it from what it holds** (the open question, decided by the maintainer:
   the calling thread by default, and the middle option where that answers
   Ctrl+C too slowly). Before each `PhotographCache.read_level`, `read_tile`
   or `read_region`, the binding asks
   `PhotographCache::reads_without_waiting`: whether the photograph's slot is
   in the map, not being made, and reads its mipmap from files on disk or
   keeps every tile of its in-core decode. It reads no file, not even the
   photograph's stamp, and takes only the cache's and the slot's locks. Such
   a read passes `Watch::AtEvents` and starts no thread without an
   `on_event` handler. Any other read passes `Watch::Polled`.

   The calling thread alone was too slow for one case. A read that waits
   while another thread of the process makes the same mipmap in the same
   cache reports nothing while it waits, so under `Watch::AtEvents` no signal
   handler ran and it answered Ctrl+C only once that build ended: the audit
   measured 1.10 and 1.25 s after SIGINT with an 8000 × 6000 PNG, against
   about 0.1 s through `run_watched`'s thread, and the wait grows with the
   build, to tens of seconds for a large photograph. Under `Watch::Polled` the
   same script answered 0.04 and 0.11 s after SIGINT, while the other build
   ran on to 2.8 and 3.9 s. A read that makes the mipmap itself stops at the
   end of the stage it is in on either path, since the build checks for
   cancellation only just after each stage's event; measured with a
   12000 × 9000 JPEG that cannot be read by region, the longest stretch
   between two checks was the 0.97 s encode of the full-resolution `-mip0`,
   and SIGINT was answered in 0.1 to 0.4 s on either path. A stage grows with
   the photograph, so one of 65535 px a side can go tens of seconds between
   checks.

   The answer is the slot's state when asked, and the read can find another
   state. When another thread starts a build or decode of the same
   photograph just after, the read waits for it on the calling thread and
   answers Ctrl+C once it ends: the worst case is the wait this decision
   removes, never a hang or a wrong result, since `Watch` chooses only the
   thread the read runs on. When the slot was evicted or the file changed
   since, the read decodes or builds on the calling thread, reporting a
   build's stages from it, or, in core, reporting nothing until it returns.

   The check costs about 0.3 µs (317 ns in a release build, a throwaway
   loop over a held slot, not a test). A cached read of that 12000 × 9000
   photograph's level 6 took 51 µs on the calling thread with the check,
   against 48 µs without it (both noisy at a few µs, measured in separate
   sessions), where step 2 measured 110 to 145 µs for cached reads through
   `run_watched`'s thread.
2. **`Watch` per binding.** `Watch::Polled` for `refine_normals`,
   `build_mipmaps`, `check_mipmaps`, `prune_mipmaps` and
   `ImagePyramidSet.read`, as § "Which calls run on a thread of their own"
   lists; `prune_mipmaps` runs on the calling thread in core, but walks the
   mipmap directories before its first count, reporting nothing, so it keeps
   its thread. `Watch::AtEvents` for `upgrade_workspace`, `DemoScene`'s three
   methods, `read_texel_agreement`, `render_patch_surfaces`,
   `to_patch_surfaces` and `drop_patch_surfaces`, as that section says. Of
   these, `read_texel_agreement`, `render_patch_surfaces`,
   `drop_patch_surfaces` and `DemoScene.render` do their work on the rayon
   pool, whose events run no handler, so a Ctrl+C during that work is answered
   at the next event from the calling thread or when the call returns, as it
   was under `run_with_progress`. Step 6's second part gave them, and
   `DemoScene.reconstruction` and `write_workspace`, `Watch::Polled`, so they
   answer within 50 ms.
3. **Other kernels that reported counts out of order** are fixed in Rust, as
   § "Counts reported out of order" decided for `refine_normals`: three more
   that these bindings reach reported from rayon workers with no ordering.
   `check_mipmaps` and `PhotographCache::get_many` (behind `build_mipmaps` and
   `ImagePyramidSet.read`) count and report under one lock, the latter its
   value `mipmaps_made` too; `read_cloud_observations` (behind
   `drop_patch_surfaces` and `refine_normals`' write-back) reports through
   `PatchCounter`. `refine_normals` holds its last count reported under a
   lock while reporting, as `PatchCounter` does, rather than reusing
   `PatchCounter`, whose unit is `patches` and which carries the `done`
   counter step 5 removes.
4. **The command line reads `collected()` from a thread**, the poller it
   already had, rather than an `on_event` handler, since that keeps each line's
   words and rate as they were and starts no thread for a binding that runs on
   the calling thread. `sfm ws upgrade` and `sfm ws mipmaps` print, every 10 s
   when it has changed, the newest count's `done`, or for a build the value
   `mipmaps_made`, which the build's `images` counts would otherwise hide.
   `sfm xform --refine-normals`, `--to-patch-surfaces` and
   `--drop-patch-surfaces`, and `sfm embed-patches`' normal refinement, use
   `_poll_count`, which prints `_poll_progress`' line every 5 s from the
   newest count, of the unit `points` for `refine_normals`, so its write-back
   counts of `patches` do not replace it. `_poll_progress` stays for the
   kernels of step 5.
5. **Errors.** A binding that raised `InterruptedError` for a run cancelled by
   its own flag now raises it for a cancelled `Progress`; the exception of a
   signal or `on_event` handler is raised as before, whatever the call
   returned.

## Decided while building step 5

Step 5 chose, where the draft was silent or did not fit the code, what is
closest to "Python does what Rust does":

1. **`PatchCounter` keeps its count and its ordering lock, and takes a
   unit.** The atomic the draft removes is the caller's `done`; the counter's
   own count of finished items stays, since it decides when a step is
   reached, and so does the lock it reports under. With the caller's counter
   gone and a unit given, `refine_normals` counts its `points` through it
   rather than through the copy of its ordering step 4 wrote
   (§ "Decided while building step 4", 3).
2. **The cluster refinement counts `clusters`.** It reported nothing through
   its `Progress` and counted only into `done`, so it now reports through a
   `PatchCounter` of `clusters` and checks for cancellation before each
   cluster as well as at each read. The viewer's index-files build gave the
   kernel 256 clusters at a time only to read the flag and report a count of
   its own (`cluster`) between batches; it now makes one call under its
   `refine patches` phase, whose count is the kernel's, about every
   hundredth of the clusters. `sfm cluster-patches` prints that count in the
   line `_poll_progress` printed, `1200/4420 patches (27%)`.
3. **The stored-bitmap render counts in order.** `render_patch_cloud_bitmaps`
   reported its `patches` counts from rayon workers with no lock; it reports
   through `PatchCounter`, as § "Counts reported out of order" requires.
4. **`refine_keypoints` calls the core batch.** The binding ran its own
   parallel loop over `refine_patch_keypoints_reporting` so that it could
   build each point's seeds lazily and pass each point's surfaces.
   `refine_patch_cloud_keypoints` gains the localizer's per-patch surface
   function, and the binding builds every point's seeds before the call, as
   the localizer's binding does: one `Option<[f64; 2]>` per view, which is
   small beside the work. The count, the cancellation check and the
   profiling bracket are the core function's.
5. **A cancelled kernel raises `InterruptedError`.** The bindings map a
   kernel's error through `kernel_err`, which raised `ValueError` for any
   error that is not a failed read; it raises `InterruptedError` for a
   cancelled one, of `PhotographReadError` or `CloudRenderError`.
6. **`Watch::Polled` for all seven**, as § "Which calls run on a thread of
   their own" lists. `read_texel_agreement`, whose core function also lost
   its counter here, keeps `Watch::AtEvents`
   (§ "Decided while building step 4", 2).
7. **The command line keeps its words and rate.** `sfm embed-patches` and
   `sfm cluster-patches` pass `_poll_count` the unit their kernel counts
   (`patches` or `clusters`), so its line is `_poll_progress`' line every
   5 s. The count it reads moves about every hundredth of the batch, where
   `done` moved at every patch.

## Decided while building step 6

The first part of step 6 chose, where the draft was silent or did not fit the
code, what is closest to "Python does what Rust does":

1. **`Watch::AtEvents` for all six**, as § "Which calls run on a thread of
   their own" says. `find_image_file_hashes` reads its `.sift` files and
   `NamedImageLists.resolve` lists its directories on the calling thread, so
   each answers Ctrl+C at the next file or directory. `save` enters its
   phases on the calling thread and gathers the image readings on the rayon
   pool, so a Ctrl+C during the gather is answered when it ends, after which
   the save writes the file and raises the handler's exception; one before
   the gather stops the save before anything is written. Step 6's second
   part gave `save` `Watch::Polled`, so a Ctrl+C during the gather is
   answered within 50 ms, and the save checks for cancellation once more
   before it writes, so a cancelled gather never writes.
2. **The gather's counts come in order.** `gather_image_readings` counted
   its images from rayon workers with no ordering, which is why the binding
   kept the largest count; it counts through `PatchCounter` with the unit
   `image`, as § "Counts reported out of order" requires.
3. **A cancelled normal step raises `InterruptedError`.** The three
   `record_phases` bindings now run under a `Progress` that can be
   cancelled, so `kernel_err` treats `NormalError::Cancelled`, and a
   cancelled photograph read inside the step, as a cancellation rather than
   a `ValueError`.
4. **The positional `progress` of `save`, `find_image_file_hashes` and
   `resolve` stays positional**, where it was, rather than becoming
   keyword-only as the step 4 and 5 bindings' are, so no caller changes for
   the type alone.
5. **The phases are no longer in the report.** A caller reads
   `progress.collected().phases()`, whose `LoggedPhase` has the fields the
   report's dicts had, a message as a `(level, text)` tuple.
   `grid_plane_detail.py` writes them to its JSON as the dicts it wrote
   before.
