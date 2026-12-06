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
the event's lifetime rather than living for the process. The design is
otherwise not decided, and one question is open at the end. Amends
[gui/operation-progress.md § "Through the Python bindings"](../gui/operation-progress.md#through-the-python-bindings)
and its non-goal *A Python-visible sink*,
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
([`crates/sfmtool-py/src/py_progress.rs`](../../crates/sfmtool-py/src/py_progress.rs))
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
([`crates/sfmtool-py/src/phase_record.rs`](../../crates/sfmtool-py/src/phase_record.rs))
wraps `sfmtool_progress::PhaseLog`. Three bench bindings,
`grown_plane_normal` ([`bench/normal.rs`](../../crates/sfmtool-py/src/bench/normal.rs)),
`pairwise_flow_normal` and `masked_plane_normal`, take `record_phases=True`,
run with a detailed `Progress` into a `PhaseRecord`, and put its list of
phase dicts in their report under `phases`. The phases are read after the
call, never during it.

**Signal handling** is done three ways, all through `SignalWatch`
([`crates/sfmtool-py/src/signals.rs`](../../crates/sfmtool-py/src/signals.rs)):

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

## The proposed Python interface

### Where it lives

A new extension submodule, `sfmtool._sfmtool.progress`, with its public home
`sfmtool.progress` (`src/sfmtool/progress.py`, a star re-export like
`sfmtool.photographs`), an entry in `_LAZY_SUBPACKAGES`, a row in
[python-bindings.md § Submodules](../python-bindings.md#submodules) and a
`tests/rust_bindings/progress/test_progress_registration.py`. A submodule
rather than root names because the binding is several classes (`Progress`,
`Phase`, `Event`, `Collected`, `Count`, `StageCount`, `LoggedPhase`), and the
root is kept to a few deliberate names (`tests/rust_bindings/reconstruction/test_reconstruction_patches_registration.py`
checks it). `ProgressCounter` leaves the root at the end of the migration,
which changes `tests/test_lazy_loading.py`'s list of root names.

The existing internal module `sfmtool._progress` keeps only what the command
line needs to print events (below); its `_poll_progress` and
`_progress_poll_loop` go.

### `Progress`

```python
class Progress:
    def __init__(self, on_event=None, *, detailed=False): ...

    # Reporting, as Rust's methods of the same names.
    def phase(self, name: str) -> Phase: ...
    def detail_phase(self, name: str) -> Phase: ...
    def message(self, level: str, text: str) -> None: ...   # "info" or "warn"
    def set_status_message(self, text: str) -> None: ...
    def count(self, done: int, total: int | None, unit: str) -> None: ...
    def set_fraction(self, f: float) -> None: ...
    def value(self, name: str, value: float) -> None: ...
    def wants(self, level: str) -> bool: ...

    # Children, as Rust's methods of the same names.
    def split(self, weights: Sequence[float]) -> list[Progress]: ...
    def split_evenly(self, n: int) -> list[Progress]: ...
    def silenced(self) -> Progress: ...
    def tapped(self, on_event) -> Progress: ...
    def forward(self, event: Event) -> None: ...
    def detailed(self, on: bool) -> Progress: ...
    @property
    def is_detailed(self) -> bool: ...

    # Cancellation.
    def cancel(self) -> None: ...
    @property
    def is_cancelled(self) -> bool: ...
    def check_cancel(self) -> None: ...   # raises InterruptedError

    # What has been reported, read from any thread at any time.
    def collected(self) -> Collected: ...


class Collected:                    # frozen: one reading, taken under one lock
    def count(self) -> Count | None: ...         # the newest count, of any unit
    def counts(self) -> list[StageCount]: ...    # the newest count of each open stage
    def fraction(self) -> float | None: ...      # the greatest seen, None before any
    def status(self) -> str | None: ...          # the latest status message
    def values(self) -> dict[str, float]: ...    # name -> latest value
    def phases(self) -> list[LoggedPhase]: ...   # the phase log
```

`Progress` reports and controls; it reads nothing back. That is Rust's split:
a Rust `Progress` only reports, and reading what was reported is the
collector's, in the viewer `Collector::count`, `counts`, `fraction` and
`status` ([`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs)).
It also keeps the reporting method `count(done, total, unit)` apart from the
reading `count()`, which one class could not hold under one name.

`progress.collected()` returns a `Collected`: what the operation's collector
has kept, copied under its lock in one step, so the count, the stage counts,
the fraction, the status, the values and the phases all describe the same
moment. Reading them as six properties of a live object would take the lock
six times, and a count could belong to a later moment than the fraction
beside it. A caller that polls takes a new `Collected` each time. Its members
are methods named after the viewer `Collector`'s, as the reading half of the
same type; `values` and `phases`, which the viewer's `Collector` has no
reader for, follow the same form. `Count` is a frozen class with `done`,
`total` and `unit`, the viewer's `Count`.

A `Progress` made by the constructor is the top of an operation: depth 0,
the range `0..1`, its own cancel flag, its own phase log, and detail as
`detailed` says. Every child (`split`, `split_evenly`, `silenced`, `tapped`,
`detailed`, and the `Phase` from `phase`) shares the top's handler, cancel
flag and collector, and differs from its parent where the Rust method
says it does: a phase one depth deeper, a split a narrower range, `silenced`
no reports, `tapped` its own handler in place of the top's, `detailed` the
other detail setting. These are the Rust semantics, and the Python methods
are thin: each builds the Rust `Progress` the object stands for and calls the
Rust method (§ "The Rust side").

`message` takes the level as the strings `"info"` and `"warn"`, the strings
`PhaseRecord` already uses for a message's level.

### `Phase`

`progress.phase(name)` returns a `Phase`, a context manager and a subclass of
`Progress`, as Rust's `Phase` derefs to a `Progress`. Entering it emits
`Enter`; leaving it emits `Leave` with the time between the two and the note.
`Phase.note(text)` sets the note, as `Phase::note` does, and
`Phase.abandon()` closes it without a `Leave`, as `Phase::cancel` does. The
Python name cannot be `cancel`: `Phase` inherits `Progress.cancel()`, which
sets the operation's cancel flag, and the Rust type has no such method to
collide with. *Abandoned* is the word `Phase::cancel`'s documentation uses
for a phase that never closes. A phase that is not recording (a
`detail_phase` with detail off) is inert, as in Rust, and its `is_recording`
property says so.

```python
with progress.phase("gather") as gather:
    rows = gather_rows(recon, progress=gather)   # a binding, nested one deeper
    gather.note(f"{len(rows)} rows")
```

### Events

`Event` is a pyo3 complex enum, one `#[pyclass]` enum with a variant for
each of Rust's:

```python
class Event:                       # a pyo3 complex enum, one class per variant
    Enter(phase: str, depth: int)
    Leave(phase: str, depth: int, took_s: float, note: str | None)
    Message(level: str, depth: int, text: str)
    Status(text: str)
    Count(done: int, total: int | None, unit: str)
    Fraction(of_whole: float)
    Value(name: str, value: float)
```

The variants and field names are Rust's `Event`'s, with `took` given in
seconds as `took_s`, the way `PhaseRecord` gives `duration_s`. In pyo3 0.30
(the version `sfmtool-py` uses) a complex enum's struct variant is a class of
its own, a subclass of `Event`, with a getter per field and a
`__match_args__` of its field names, so a handler can use `match` with
keyword or positional patterns and `isinstance(e, Event)` holds for every
variant. Events are owned copies: the Rust event's borrowed names and text
are copied once, in the sink.

It is an enum because Rust's `Event` is one: the Python type mirrors it
variant for variant, `isinstance(e, Event)` says that something is an event
of any kind, and `match` picks the kind. Seven separate classes would give
seven public names with no common type unless one were added. It is the
first `#[pyclass]` enum in `sfmtool-py`, so step 2's registration test is
the first to check an enum and its variant classes.

### Delivery: a queue the calling thread drains

The Rust sink never calls Python. It records each event in the operation's
collector (§ "The collector") as it arrives and, when the `Progress` has a handler, appends an
owned copy of the event to a queue that `run` makes for that one binding
call (a mutex and a condition variable), all without the GIL. While the
call runs, the thread that made it waits on that queue with the GIL
released, and wakes when events arrive or 50 ms pass. Each time it wakes it
takes the GIL once, runs Python's signal handlers, and calls `on_event` with
every queued event, in order. When the run finishes it drains what is left
and returns. `on_event` receives every event, in the order the sink received
them, as a Rust sink would; nothing is merged or dropped.

So the events of one binding call reach `on_event` on the thread that made
the call, with the GIL held, never from a rayon worker. It can print with
`click.echo`, or call `progress.cancel()`. An exception it raises cancels the
run and is raised from the binding once the run has stopped, as a signal
handler's exception is today.

**Several Python threads.** A Rust sink is `Fn + Sync` and is "called from
whichever thread reported, including rayon workers"
([`Progress::to`](../../crates/sfmtool-progress/src/lib.rs)); the type
promises neither one caller at a time nor one order across threads. Python
follows it. `on_event` is called from any thread that reports into the
`Progress` (Python code calling its methods) or waits on a binding call under
it, and two such threads can call it at once. The events reported on one
thread, and those of one binding call, arrive in the order they were
reported; events from different threads or different calls may interleave.
A handler that keeps state across calls guards that state itself, with a
`threading.Lock` for example. The `Progress` takes no lock around delivery:
such a lock would be held while calling Python with the GIL, and a thread
that held the GIL while waiting for the lock would deadlock with it. Nor does
a `Progress` refuse a second thread. A caller that uses its `Progress` from
one thread sees one thread and needs no lock.

A `Progress` with no `on_event` queues nothing: its collector keeps what it
keeps, and that is all. The sink records into it as the events arrive, on
whatever thread the call runs, so `collected()` is current while the call
runs and not only when it returns. That is what replaces `ProgressCounter`:
a background thread that echoes progress every few seconds takes
`progress.collected()` and reads its `count()`, `counts()` or `fraction()`
instead of `counter.value`, and gets the total and unit with the count. A
caller that wants the counts of one unit in particular, whatever else is
counted beside it, keeps them itself in `on_event`, as the collector does not
keep counts by unit (§ "The collector").

Events that Python code reports outside a binding call (with
`progress.message(...)` between two binding calls, say) go to `on_event` at
once, on the reporting thread, since that thread holds the GIL already.

### Detailed phases

In Rust, whoever builds the `Progress` sets its detail with
`.detailed(on)`, and a kernel reads it with `is_detailed()` or opens
`detail_phase`s that record only when it is on. The viewer is such a builder:
its collector builds every operation's `Progress` with
`Progress::to(sink).detailed(self.detail)`
([`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs)),
and the Action Log's **Detailed timing** checkbox or the MCP tool
`set_timing_detail` sets that one switch
([operation-progress.md § "Turning on detail"](../gui/operation-progress.md#turning-on-detail)).
Python does the same: whoever builds the `Progress` sets
`Progress(detailed=...)`, `progress.detailed(on)` returns a child with the
setting changed, and a binding runs the Rust function with the detail of the
`Progress` it was given. This replaces `record_phases=True`: a caller that
wants the phases of `grown_plane_normal` passes
`progress=Progress(detailed=True)` and reads `progress.collected().phases()`
afterwards.

How a user of the command line asks for detail is outside this draft, and is
decided by the first command that wants it. One shape that matches the
viewer's single switch is a global `sfm` option that each command passes into
the `Progress` it builds.

### The phase log

`Collected.phases()` returns the phases the operation had closed when the
`Collected` was taken, as `sfmtool_progress::PhaseLog` keeps them: in the order entered, a phase before
the phases inside it, each with its note, its start (seconds from when the
top `Progress` was made), its duration and its messages. `LoggedPhase` is a
frozen class with `name`, `depth`, `note`, `start_s`, `duration_s` and
`messages`, a list of `(level, text)` pairs. These are the fields
`PhaseRecord` gives today, as attributes instead of dict keys. `PhaseLog`'s
limit carries over: under phases opened on several threads at once at one
depth, a phase can be lost.

### Cancellation and Ctrl+C

`progress.cancel()` sets the operation's cancel flag, from any thread, and
every binding running under that `Progress` or any child of it stops at its
next check and raises `InterruptedError`, as a cancelled binding does today.
`check_cancel()` raises `InterruptedError` when the flag is set, for a Python
loop between binding calls.

A cancelled `Progress` stays cancelled. There is no way to clear the flag,
as there is none in Rust, where the flag is an `AtomicBool` the caller owns
and a cancelled operation is over; a caller that wants to run again makes a
new `Progress`.

Every binding that takes progress runs Python's signal handlers while it
runs, with or without a `Progress`, as § "Which calls run on a thread of
their own" says. A handler that raises (`KeyboardInterrupt` for Ctrl+C) sets
the cancel flag, and its exception is raised from the binding whatever the
run returned, as `SignalWatch::finish` does today. With `progress=None` the
binding makes a private flag, as `run_with_progress` does today.

### Reporting from Python, and passing a child to a binding

Python orchestration code reports the same way Rust code does, through the
methods above, and hands a child to each binding it calls. Each binding's
events then arrive at the same `on_event`, at the child's depth, with
fractions inside the child's range:

```python
progress = Progress(on_event=show)
with progress.phase("embed patches") as embed:
    read, refine = embed.split([1, 4])
    pyramids = ImagePyramidSet.read(recon, progress=read)
    recon, report = refine_normals(recon, images, progress=refine)
```

`tapped(on_event)` gives Python the same hook Rust has: the child's events go
to the given function instead of to the parent's handler, and the function
passes on what it chooses with `parent.forward(event)`. A tapped child's
events are queued with its function, and the calling thread calls that
function with them in place of `on_event`. A Python caller that compares
two runs by their `cost` values reads them this way.

### Example: `sfm pick-images`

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

### What is not bound, and why

- `Progress::none()` is `progress=None`, and `Progress::to(sink)` with
  `cancelled_by(flag)` is the constructor: a Python `Progress` owns its
  handler and its cancel flag, so a Python caller cannot hand it a flag of
  its own; `cancel()` sets the one it has.
- The `progress_info!`, `progress_warn!`, `progress_status!` and
  `progress_note!` macros exist to skip formatting when nothing listens. A
  Python f-string is evaluated before the call, so Python gets the methods,
  and `wants` and `Phase.is_recording` for a caller that wants to skip the
  work.
- `Cancelled` is `InterruptedError`, as each binding raises it today.
- `PhaseLog` is not a class of its own: each top `Progress`'s collector
  keeps one, and `Collected.phases()` reads it.
- `Level` is the strings `"info"` and `"warn"`, and `Debug` is `__repr__`.

## The Rust side

### How a binding takes it

A binding declares `progress: Option<PyRef<'_, PyProgress>>` with the default
`None`, and runs its core call through one helper in a new
`crates/sfmtool-py/src/progress.rs` (the file that replaces
`py_progress.rs`, `phase_record.rs` and `signals.rs`):

```rust
let report = crate::progress::run(py, progress.as_deref(), |progress| {
    core_pick_images(&sequences, &mut *source, &options, progress)
})?;   // PyResult<Result<T, E>>: the signal's or handler's exception, else the run's result
let report = report.map_err(pick_images_err)?;
```

`run` releases the GIL and runs the call under a Rust `Progress` built from
the Python object (its sink, its cancel flag, its position and its detail),
either on a scoped thread while the calling thread waits, drains and runs
signal handlers as § "Delivery" describes, or on the calling thread itself.
A panic on the call's thread is resumed on the calling thread, as
`refine_normals` and `run_watched` do now. `run` is the one copy of that
loop; `run_with_progress`, `run_watched`, the loop in `refine_normals` and
`SignalWatch` used from a sink all go.

### Which calls run on a thread of their own

Starting a thread costs time a short call should not pay, so `run` starts
one only when the call has something to deliver while it runs:

- **The `Progress` has a handler** (`on_event`, or a tapped child's
  function). The handler is called on the calling thread during the call,
  which needs that thread free to wait and drain.
- **The binding answers Ctrl+C within 50 ms**, which it says by calling
  `run` with a watch argument rather than by anything the caller passes.
  These are the bindings that do so today, through `refine_normals`' loop or
  `run_watched` (`refine_normals`; `PhotographCache.read_level`, `read_tile`,
  `read_region` and `build_mipmaps`; `check_mipmaps`, `prune_mipmaps`;
  `ImagePyramidSet.read`), and the patch kernels that gain Ctrl+C in step 5
  (`refine_cluster_patches`, `localize_keypoints`,
  `validate_member_coherence`, `refine_keypoints`, `render_bitmaps`,
  `read_observations`, `select_views`). Their work runs on the rayon pool, so
  no event they report comes from the main thread, where alone CPython runs
  signal handlers.

Every other call runs on the calling thread with the GIL released, with
`progress=None` or with a `Progress` that has no handler. Its collector
still records the events as they arrive. Its sink runs the signal
handlers at each event reported from the calling thread, as `pick_images`,
`upgrade_workspace` and `signals::run_with_progress` do today, and skips
that at an event from any other thread, where it would take the GIL and run
no handler. So every call that answers Ctrl+C with `progress=None` today
still does: `pick_images`, `upgrade_workspace`, `DemoScene`'s three methods,
`read_texel_agreement`, `render_patch_surfaces`, `to_patch_surfaces` and
`drop_patch_surfaces` check at each event from the calling thread, and the
calls in the second list above get their thread whether or not a `Progress`
is given. `SfmrReconstruction.save`, `find_image_file_hashes` and
`NamedImageLists.resolve` answer Ctrl+C at events from the calling thread,
which none of them does today.

A call that runs on the calling thread and is given a handler later, by a
caller that passes a `Progress` with `on_event`, pays for the thread; that
caller asked for live delivery. Step 2 measures both paths: the time `run`
adds to a call that returns at once, on the calling thread and on a scoped
thread, so the second list can be checked against what the thread costs.

### What the Python object holds

`Progress<'a>` borrows its sink and its cancel flag, so a Python object
cannot hold one. The Python `Progress` holds instead an
`Arc<Shared>`, where `Shared` owns the sink's state (the collector, holding
the kept counts, fraction, status and values and the `PhaseLog` under one
mutex, and the handler) and the `AtomicBool` cancel flag, plus the position
of this child in the operation: its depth, its range, its detail, and whether
it is silenced or tapped. The queue is not in `Shared`: `run` makes one for
each binding call (§ "Delivery"). `run` and each reporting method build a
`Progress<'_>` that borrows from that `Arc` for the length of the call.
Children are new Python objects over the same `Arc` with another position.
`collected()` takes the collector's mutex once and copies what it holds into
a new `Collected`, which owns its copy and holds no reference to `Shared`.

### What `sfmtool-progress` gains

A child's position cannot be rebuilt from outside the crate today: `depth`,
`offset` and `extent` are private, `split` takes a fixed-size array, and a
`Phase` guard borrows the sink. Three additions, each small and each kept
inside the crate's guarantees:

- `Progress::position(&self) -> Position` and `Progress::at(self, Position)
  -> Self`, where `Position` is an opaque `Copy` value holding depth, offset
  and extent. A position can only come from an existing `Progress`, so `at`
  cannot widen a range the caller was not given.
- `Progress::split_weights(&self, weights: &[f32]) -> Vec<Progress<'a>>`,
  with `split` rewritten over it, so the normalisation stays in one place.
- An owned phase: `Progress::enter(&self, name: &str) -> OpenPhase` and
  `OpenPhase::leave(self, &Progress, name: &str)`, where `OpenPhase` holds
  the depth, the start time, the note and whether it records, and borrows
  nothing, with `OpenPhase::position(&self) -> Position` for the position
  one depth deeper that the phase's own `Progress` stands at (the same
  position when it is not recording). `Phase`'s `Drop` is rewritten over
  it, with the name it holds. The Python `Phase` holds an `OpenPhase` and
  its name, a `String`, between `__enter__` and `__exit__`.

These rest on a fourth change, made first (§ "Names that live as long as the
event").

### Names that live as long as the event

`Event`'s names are `&'static str` today: an `Enter`'s and a `Leave`'s
`phase`, a `Count`'s `unit` and a `Value`'s `name`, and so are the
parameters of `Progress::phase`, `detail_phase`, `count` and `value`. A
Python string is not `'static`, and keeping each name Python gives for the
life of the process would tie it to the process rather than to the
`Progress` it was reported through. The proposed change gives the names the
event's lifetime, as the message text already has: `Event<'a>`'s `phase`,
`unit` and `name` become `&'a str`. `Progress::phase` and `detail_phase` take
`name: &'a str`, the lifetime of the `Progress`'s sink, since the `Phase`
guard holds the name until it drops; `count` and `value` take a `&str` that
lives for the call. A kernel passes string literals and is unchanged. A name
from Python lives as long as the call that reports it, or as long as the
Python `Phase` that holds it.

A sink that keeps a name past the call copies it, as it already copies the
text. Every sink that keeps one stops compiling until it does, since the
event's lifetime is shorter than the field it would be stored in, so the
compiler lists them. A `grep` of the workspace for sinks that match `Enter`,
`Leave`, `Count` or `Value` finds these that keep a name:

- `sfmtool_progress::PhaseLog`
  ([`phase_log.rs`](../../crates/sfmtool-progress/src/phase_log.rs)):
  `LoggedPhase::name` becomes a `String`, one copy per phase entered. Its
  readers (`PhaseRecord::to_list` in `sfmtool-py`, and two tests in
  `crates/sfmtool-core/src/bench/tests/reference_view.rs`) read it as a
  `&str`.
- The viewer's collector
  ([`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs)):
  the phase name it keeps for each open and closed phase, the `Count`'s
  `unit`, and the name in its `Fold` key become `String`s, and its `enter`
  and `leave` take `&str`. A name is copied once per phase entered; a unit
  once per count kept.
- The race of two bundle adjustments
  ([`crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs`](../../crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs)):
  its `Held` events, which hold a solve's events back before forwarding
  them, keep the phase, unit and value names as `String`s.
- The crate's own tests (`crates/sfmtool-progress/src/tests.rs`) and doc
  tests, and the test sinks elsewhere that push a name into a
  `Vec<&'static str>`: about twenty test files in `sfmtool-core` and
  `sfm-explorer` match. Each copies the name or compares it inside the sink.

A sink that only matches a name against a literal (`phase: "render"`,
`name: COARSEST_PUBLISHED`) or reads it during the call, as most do, is
unchanged. The cost is one allocation per phase entered or count kept, in the
collectors that keep them, and none for a sink that keeps nothing.

### The collector

Rust's `Progress` keeps nothing: it passes every event to the sink in the
order it was reported, and what to keep is the collector's choice. Each top
`Progress` has a collector, which `collected()` reads, and it keeps what the
viewer's collector keeps
([`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs),
its handling of `Event::Count` and `Event::Fraction`): the latest count, and
the greatest fraction seen, which is the collector's half of the
monotonicity guarantee the crate's documentation puts on the collector
([`crates/sfmtool-progress/src/lib.rs`](../../crates/sfmtool-progress/src/lib.rs),
"Two guarantees, and only one of them lives here";
[operation-progress.md § "Nesting"](../gui/operation-progress.md#nesting)).
Under the shared mutex it keeps the greatest fraction, the latest status and
the latest value for each name, and it keeps counts exactly as the viewer's
collector does (its `count` and `staged` fields, and its `Collector::count`
and `Collector::counts`):

- **`Collected.count()`**: the newest count the operation reported, of any
  unit, as a `Count`, or `None` before any.
- **`Collected.counts()`**: the newest count of each stage that reported one
  and is still open, outermost first, as a list of `StageCount`. A count
  belongs to the stage that was innermost when it arrived (the top of the
  operation when no phase was open) and is dropped when that stage closes,
  so a finished round's iteration count does not stay beside the next
  round's. Where no stage that counted is still open, the list is the newest
  count alone. `StageCount` is a frozen class with `count`, a `Count`, and
  `under_way`, as the viewer's `StageCount` is. `under_way` is true while a
  stage is open inside the one that reported the count: a solve
  that has counted four rounds and has its fifth open is under way on the
  fifth. It is false for the newest count standing in for a stage that has
  closed.

These are the viewer's names for the same two readings
([operation-progress.md § "In the viewer"](../gui/operation-progress.md#in-the-viewer)).
`Collected.fraction()` is `None` before any fraction, as the viewer's
`Collector::fraction` is. The collector does not keep counts by unit, as the
viewer's does not; a caller that wants the counts of one unit keeps them in
`on_event`, as the pick-images example does. The collector is shared by every
call and thread
under one `Progress` and follows the open stages from the `Enter` and
`Leave` events alone, as the viewer's collector does, so it has the
collector's limit: when several threads or calls open phases at once, a
count can be given to the wrong stage.

A kernel that reports its counts out of order is fixed in Rust, where the
counts are made, rather than by a collector that guesses which count is
current. `PatchCounter` already orders its reports, holding a mutex while it
reports and dropping a count lower than one already reported.
`refine_normals`' core loop
([`crates/sfmtool-core/src/bench/refine_normals.rs`](../../crates/sfmtool-core/src/bench/refine_normals.rs))
reports from rayon workers with no such ordering, which is why its binding
keeps the largest count today; it changes to report as `PatchCounter` does,
in step 4.

## Why it is shaped this way

**Why not call Python from the sink.** The sink is called from whichever
thread reports, including rayon workers, so a sink that calls Python takes
the GIL on worker threads, in the middle of parallel work, once per event.
Every worker that reports then waits for every other, and for any Python
thread that holds the GIL. The bindings that check signals from their sink
already take the GIL on every event; nothing in the repository measures what
that costs, and a reporting rate (one event per pair matched in
`pick_images`, one per 1% of a batch through `PatchCounter`) has kept it from
mattering. A handler that prints would hold the GIL far longer than a signal
check does. The queue keeps the sink free of the GIL whatever the handler
does, and the calling thread takes the GIL once per batch of events.

**Why not let Python poll a queue from its own thread.** A background Python
thread can take `collected()`, and that stays possible. But a Python thread
other than the main thread cannot run signal handlers, so the binding would
still need its own wait loop for Ctrl+C, and the caller would need a thread
for every live display. Draining on the calling thread gives one loop that
does both, and runs the handler on the thread where the caller's code runs.

**Why the calling thread, specifically.** It is the main thread in every CLI
command, the only thread where CPython runs signal handlers, and the thread
that waits anyway. `refine_normals` and `run_watched` already wait there for
Ctrl+C; this adds the drain to that loop.

**Why one class rather than a counter and a record.**
[STANDARDS.md § "One interface, no progress variants"](../STANDARDS.md#one-interface-no-progress-variants)
says a caller that wants no reporting passes nothing, and that there is one
interface rather than a variant per kind of reporting. Today a Python caller
chooses between a `ProgressCounter` for a count, `record_phases=True` for
phases, and nothing for everything else; and core carries a `done` atomic
beside its `Progress` for the counter's sake. `progress=None` is the Python
spelling of `&Progress::none()`, so a binding's `progress=None` default is the
one interface, not a second.

**Why the Python methods call Rust.** Mapping a split's fraction into the
parent's range, clamping, depth, and the inert detail phase are the Rust
type's logic. A Python reimplementation would be a second copy that drifts
([STANDARDS.md § "Logic lives in Rust"](../STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)).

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

**STANDARDS.md § "Long-running functions take a Progress"**, its last
bullet:

> - A Python-facing binding of such a function that takes no `progress`
>   argument: a `sfmtool.progress.Progress`, default `None`, that the
>   binding runs the function under through `progress::run` in
>   `crates/sfmtool-py/src/progress.rs`.

and § "One interface, no progress variants" gains: a core function takes no
counter, flag or callback beside its `&Progress`, and a binding takes no
`record_phases` or counter argument beside `progress`.

**python-bindings.md**: the root table loses `ProgressCounter`; the
`PhaseRecord` paragraph is replaced by a sentence pointing at the `progress`
submodule; § "Signal handlers during a run" says every binding that takes
`progress` runs the handlers through `progress::run`: every 50 ms from the
calling thread for a call that runs on a thread of its own, and at each event
reported from the calling thread for the rest; bindings that take no
`progress` do not run them; § Submodules gains `### progress`.

**gui/operation-progress.md § "Through the Python bindings"** says what this
draft's § "The proposed Python interface" and § "Why it is shaped this way"
say, shortened, and the non-goal *A Python-visible sink* is deleted.

**cli/image-feature/pick-images-command.md** and
**core/analysis/pick-images.md** describe the `pilot vote` phase, its
message, and the binding's `progress`.

## Steps

Each step is one pull request, and each leaves the tree consistent.

1. **Names that live as long as the event.** `sfmtool-progress`'s `Event`
   names become `&'a str`, `Progress::phase` and `detail_phase` take a
   `&'a str` and `count` and `value` a `&str`, `LoggedPhase::name` becomes a
   `String`, and the sinks that keep a name copy it (§ "Names that live as
   long as the event"). No Python change.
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
   `ProgressCounter` stays.
3. **`pick_images`, the first user.** The core walk opens `pilot vote` and
   emits the vote's message; the binding takes a `Progress`; `sfm
   pick-images` prints events as they arrive. `ProgressCounter` leaves
   `pick_images` only.
4. **The bindings that already run Ctrl+C**, one PR: `refine_normals`, whose
   core loop orders its counts as `PatchCounter` does, the photograph cache,
   `upgrade_workspace` and the `run_with_progress` users. `SignalWatch`,
   `run_with_progress` and `run_watched` go.
5. **The patch kernels and their core `done` parameters**, one PR:
   `refine_cluster_patches`, `localize_keypoints`, `validate_member_coherence`,
   `refine_keypoints`, `render_bitmaps`, `read_observations`, `select_views`,
   and `PatchCounter`'s atomic. `_poll_progress` goes.
6. **The rest and the removals**: `save`, `find_image_file_hashes`,
   `NamedImageLists.resolve`, the three `record_phases` bindings, the Python
   pipeline functions with a print-function `progress`, then
   `ProgressCounter` and `PhaseRecord` themselves, and the standing specs
   rewritten as § "What the standing specs say after" says.

## Open questions

1. **The photograph reads.** `PhotographCache.read_level`, `read_tile` and
   `read_region` run on a thread of their own today, through `run_watched`,
   because a read can make a missing mipmap on the rayon pool; a read of a
   tile already in memory is among the shortest calls in the list. Should
   they keep the thread, and with it Ctrl+C within 50 ms during a mipmap
   build, or run on the calling thread and answer Ctrl+C only at events from
   it? Step 2's measurement of the thread's cost is the evidence.
