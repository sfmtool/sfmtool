# Progress in Python

A long computation in sfmtool's Rust core reports, as it runs, which stage it
is in and what each stage cost, remarks worth keeping, what it is doing now,
how far along it is and numbers it reached, and it can be told to stop. Rust
code passes it a `Progress` parameter for that
([gui/operation-progress.md](gui/operation-progress.md)). `sfmtool.progress` is
the Python binding of that parameter: a Python caller makes a `Progress`,
passes it to a binding, receives every event the computation reports while the
call runs, on the thread that made the call, reads what has been reported from
any thread at any time, reports into it from Python, and cancels it. The rule
the binding follows is that Python does what Rust does: each Python method is
the Rust method of the same name, and what the binding keeps is what the
viewer's collector keeps.

The bindings that take one, each as `progress: Progress | None = None`, are
`sfmtool.analysis.pick_images`
([core/analysis/pick-images.md § Python bindings](core/analysis/pick-images.md#python-bindings)),
`sfmtool.ops.run` ([ops.md](ops.md#the-surfaces)),
`sfmtool.bench.find_nearby_tracks`,
`nearby_points`,
`nearby_cluster_tracks`, `guided_matches` and `constellation_seeds`
([core/bench/nearby-sources.md](core/bench/nearby-sources.md)),
`PhotographCache.read_level`, `read_tile`,
`read_region` and `build_mipmaps`, `check_mipmaps`, `prune_mipmaps`,
`ImagePyramidSet.read`, `upgrade_workspace`, `DemoScene.render`,
`reconstruction` and `write_workspace`, `SfmrReconstruction`'s
`read_texel_agreement`, `render_patch_surfaces`, `to_patch_surfaces`,
`drop_patch_surfaces`, `select_point_subset`, `filter_observations_by_mask`,
`drop_repeat_observations`, `from_data`, `save`, `find_image_file_hashes`,
`reprojection_noise_px`,
`reprojection_noise`, `point_or_bearing_scores`, `inspect_point`,
`classify_points_at_infinity` and `find_points_at_infinity`,
`sfmtool.reconstruction.select_point_subset_of_tracks`,
`sfmtool.geometry.grow_reconstruction`
([core/geometry/grow-reconstruction.md](core/geometry/grow-reconstruction.md)),
`resect_images_most_correspondences_first`
([core/geometry/most-correspondences-first-resection.md](core/geometry/most-correspondences-first-resection.md)),
`bundle_adjust_point_subset` and `bundle_adjust_point_subset_at_focals`
([core/geometry/point-subset-adjustment.md](core/geometry/point-subset-adjustment.md)),
`covisible_image_pairs`, `homography_rotation_edges`, `ray_rotation_edges`,
`average_rotations` and `fit_rotation_only`
([core/geometry/rotation-only-start.md](core/geometry/rotation-only-start.md)),
`average_translations` and `direction_reading`
([core/geometry/translation-averaging.md](core/geometry/translation-averaging.md)),
`rotation_init`
([core/geometry/rotation-init.md](core/geometry/rotation-init.md)),
`NamedImageLists.resolve`, `sfmtool.bench.grown_plane_normal` and
`masked_plane_normal`, `sfmtool.matching.background_floor_clusters` and
`clusters_to_pair_matches`
([core/features/track-cluster-matching.md](core/features/track-cluster-matching.md#python)),
`sfmtool.matching.refine_cluster_patches`, `sfmtool.flow`'s
`compute_optical_flow`, `compute_optical_flow_with_init` and
`compute_optical_flow_timed`
([core/features/optical-flow.md](core/features/optical-flow.md#python-bindings)),
`PatchCloud`'s `from_reconstruction`, `from_tracks`, `select_views`,
`localize_keypoints`, `refine_keypoints`, `validate_member_coherence`,
`render_bitmaps` and `read_observations`,
`sfmtool.patches.spawn_candidate_tracks`
([core/patch/candidate-track-spawning.md](core/patch/candidate-track-spawning.md)),
`sfmtool.spherical.PerSphericalTileSourceStack.build_rotation_only`
([core/spherical/per-spherical-tile-source-stack.md](core/spherical/per-spherical-tile-source-stack.md)),
and `sfmtool.patches.refine_photometric_ransac`
([core/spherical/photometric-subsets-ransac.md](core/spherical/photometric-subsets-ransac.md))
and `render_consensus_atlas`
([core/spherical/tile-batched-consensus-atlas.md](core/spherical/tile-batched-consensus-atlas.md));
§ "How a binding takes it" says which run on a thread of their own. A
binding takes no other counter or phase record: a caller reads the counts
and the phases from the `Progress` it passed, as `grown_plane_normal`'s
phases are read with `progress.collected().phases()` after a call given
`Progress(detailed=True)`. Python's own pipeline functions that report
progress, `embed_patches`, `render_patches`, the renderer `sfm
render-patches` calls, and `undistort_reconstruction_images`, the work of
`sfm undistort`, take a `Progress` too and report through it, as
§ "Python's own pipeline functions" says.

## Python interface

The classes are in [`crates/sfmtool-py/src/progress.rs`](../crates/sfmtool-py/src/progress.rs)
and the files beside it, bound as `sfmtool.progress`.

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
    is_detailed: bool                                       # property

    # Cancellation.
    def cancel(self) -> None: ...
    is_cancelled: bool                                      # property
    def check_cancel(self) -> None: ...                     # raises InterruptedError

    # What has been reported, from any thread at any time.
    def collected(self) -> Collected: ...


class Phase(Progress):              # a context manager
    def note(self, text: str) -> None: ...
    def abandon(self) -> None: ...
    is_recording: bool                                      # property


class Event:                        # a pyo3 complex enum, one class per variant
    Enter(phase: str, depth: int)
    Leave(phase: str, depth: int, took_s: float, note: str | None)
    Message(level: str, depth: int, text: str)
    Status(text: str)
    Count(done: int, total: int | None, unit: str)
    Fraction(of_whole: float)
    Value(name: str, value: float)


class Collected:                    # one reading, copied under one lock
    def count(self) -> Count | None: ...         # the newest count, of any unit
    def counts(self) -> list[StageCount]: ...    # the newest count of each open stage
    def fraction(self) -> float | None: ...      # the greatest seen
    def status(self) -> str | None: ...          # the latest status message
    def values(self) -> dict[str, float]: ...    # name -> latest value
    def phases(self) -> list[LoggedPhase]: ...   # the phase log

class Count:        done: int; total: int | None; unit: str
class StageCount:   count: Count; under_way: bool
class LoggedPhase:  name: str; depth: int; note: str | None; start_s: float
                    duration_s: float; messages: list[tuple[str, str]]
```

```python
from sfmtool.progress import Event, Progress

def show(event):
    match event:
        case Event.Message(level="warn", text=text):
            print(f"warning: {text}")
        case Event.Count(done=done, total=total, unit=unit):
            print(f"{done}/{total} {unit}")

progress = Progress(on_event=show, detailed=True)
with progress.phase("embed patches") as embed:
    read, refine = embed.split([1, 4])
    # each a binding that takes `progress`, nested one depth under the phase
    pyramids = read_pyramids(recon, progress=read)
    recon = refine_patches(recon, pyramids, progress=refine)
for phase in progress.collected().phases():
    print(f"{'  ' * phase.depth}{phase.name}: {phase.duration_s:.2f} s")
```

### Why it is shaped this way

**`Progress` reports and controls; `Collected` reads.** A Rust `Progress`
only reports, and reading what was reported is a collector's job: the viewer's
`Collector::count`, `counts`, `fraction` and `status`. Python keeps the split,
and it lets the reporting method `count(done, total, unit)` and the reading
`count()` keep the Rust names on two classes. `collected()` copies everything
the collector holds under its lock in one step, so a count, the fraction
beside it and the values describe the same moment; six properties read from a
live object would take the lock six times, and a count could be from a later
moment than the fraction beside it.

**Each method calls the Rust method.** Mapping a split's fraction into its
parent's range, clamping, depth and the inert detail phase are the Rust type's
logic; a Python copy would drift from it
([STANDARDS.md](STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)). A
Python `Progress` holds what a Rust `Progress` borrows, and builds a Rust
`Progress` standing where the Python one stands for the length of each call
(§ "What the Python object holds").

**`Event` is a pyo3 complex enum** because Rust's `Event` is an enum: each
variant is a class of its own and a subclass of `Event`, with a getter per
field and a `__match_args__` of the field names, so `isinstance(e, Event)` holds
for every event and `match` picks the kind by keyword or by position. The field
names are Rust's, with `took` given in seconds as `took_s`; `level` is
`"info"` or `"warn"`. An event is an owned copy, made once in the sink.

**One `Progress`, not a counter and a phase record.** A caller that wants a
count, the phases or a way to stop the call passes a `Progress` and reads them
from it; `progress=None` is the Python spelling of `&Progress::none()`, so a
binding's default is the one interface, not a second
([STANDARDS.md § "One interface, no progress variants"](STANDARDS.md#one-interface-no-progress-variants)).
No binding takes a counter or a `record_phases` flag beside `progress`, and
no core function takes a `done` counter beside its `&Progress` for a binding
to read.

**`Phase` is a subclass of `Progress`**, as Rust's `Phase` derefs to one. Its
method that closes without a `Leave` is `abandon`, the word `Phase::cancel`'s
documentation uses, since `cancel` is `Progress.cancel()`, which sets the
operation's cancel flag.

### What is not bound

`Progress::none()` is `progress=None`. `Progress::to(sink)` with
`cancelled_by(flag)` is the constructor: a Python `Progress` owns its handler
and its cancel flag, so a caller cannot hand it a flag of its own. The
`progress_info!` family exists to skip formatting when nothing listens, and a
Python f-string is evaluated before the call, so Python has the methods, with
`wants` and `Phase.is_recording` for a caller that wants to skip the work.
`Cancelled` is `InterruptedError`; `Level` is the strings `"info"` and
`"warn"`; `PhaseLog` is `Collected.phases()`.

## Behaviour

### A top `Progress` and its children

A `Progress` made by the constructor is the top of an operation: depth 0, the
range `0..1`, its own cancel flag, its own collector, its handler, and
detail as `detailed` says. Every child (`split`, `split_evenly`, `silenced`,
`tapped`, `detailed`, and a `Phase`) shares the top's cancel flag and collector,
and differs from its parent where the Rust method says: a phase one depth
deeper, a split a narrower range, `silenced` no reports and detail off,
`tapped` its own handler in place of the operation's sink, `detailed` the other
detail setting. `collected()` on any child reads the top's collector.

A tapped child's events go to its function and nowhere else, as in Rust: the
operation's collector and handler see only what the function passes on with
`forward` on the parent. `forward(event)` sends an event as it is, depth and
fraction included, and raises `ValueError` for an event made in Python with a
level other than `"info"` or `"warn"` or a `took_s` that is not a finite
number of seconds of at least 0.

### Phases

`progress.phase(name)` returns a `Phase` that is not yet open. Entering its
`with` block opens it, reporting its `Enter`; leaving the block reports its
`Leave`, with the time between the two and its note, whether the block ends
normally or by an exception, which is not suppressed. `note(text)` sets the
note, `abandon()` closes the phase without a `Leave`, and `is_recording` is
false for a `detail_phase` with detail off and for a phase of a `silenced`
`Progress`, which report nothing.

Inside the block the `Phase` is a `Progress` one depth deeper over its parent's
range, at its parent's depth when it is not recording. Outside the block, before
it is entered or after it is left, reporting through it, passing it to a
binding, making a child of it, `note`, `abandon` and `is_recording` raise
`RuntimeError`; a child made inside the block keeps working after it. A phase
is entered once: entering it again, and leaving it twice or before entering
it, raise `RuntimeError`. A `Phase` dropped while open is abandoned, with no
`Leave`: Python drops an object when the garbage collector gets to it, and a
`Leave` reported then would call `on_event` at an arbitrary point, so the
`with` block is the phase's one close that reports.

### Delivery

`on_event` receives every event, in the order the sink received it; nothing is
merged or dropped. The events of one binding call reach it on the thread that
made the call, with the GIL held, never on a rayon worker, so it can print or
call `progress.cancel()`. An event Python code reports reaches it at once, on
the reporting thread, and an exception it raises then is raised from the
reporting method and does not set the cancel flag, since the code interrupted
is the caller's own. A tapped child's function receives that child's events the
same way.

`on_event` is called from every thread that reports into the `Progress` or
waits on a binding call under it, and two such threads can call it at once,
as a Rust sink can be called from any thread. The events reported on one
thread, and those of one binding call, arrive in the order reported; events of
different threads or calls may interleave. A handler that keeps state across
calls guards it itself. The `Progress` takes no lock around delivery: such a
lock would be held while calling Python, and a thread holding the GIL while
waiting for it would deadlock with the holder.

### What the collector keeps

The collector is shared by every child and thread of one operation, under one
mutex. It keeps what the viewer's collector keeps, through the same type,
`sfmtool_progress::LiveState`
([gui/operation-progress.md § "In the viewer"](gui/operation-progress.md#in-the-viewer)):

- `count()`: the newest count of any unit, or `None` before any.
- `counts()`: the newest count of each stage that reported one and is still
  open, outermost first. A count belongs to the stage innermost when it arrived
  (the top when no phase was open) and goes when that stage closes. Where no
  stage that counted is still open, the list is empty.
  `under_way` is true while a stage is open inside the one that reported the
  count.
- `fraction()`: the greatest fraction reported, so it never runs backwards, or
  `None` before any.
- `status()`: the latest status.

Beside those it keeps the latest value of each name, in the order the names
were first reported, and the phase log, `sfmtool_progress::PhaseLog`: the
phases closed, in the order entered, a phase before the phases inside it, each
with its note, its start counted from when the top `Progress` was made, its
duration and its messages. The collector follows the open stages from the
`Enter` and `Leave` events by depth, so when several threads or calls open
phases at once a count can be given to the wrong stage, and `PhaseLog` can lose
a phase opened concurrently at one depth. It does not keep counts by unit; a
caller that wants the counts of one unit keeps them in `on_event`.

Since the collector keeps the latest count, a call reports its counts in
order, and a kernel that would report them out of order is put right in Rust,
where the counts are made, rather than by a collector that guesses which count
is current. A kernel that counts from several threads either counts through
`PatchCounter` (in `sfmtool_core::patch`), which reports about every hundredth
of the way under a lock and drops a count lower than one it has reported --
`refine_normals`', `refit_points`' and `expand_track_views`' points, the patch
kernels' patches, the
cluster refinement's clusters, `read_cloud_observations`,
`render_patch_cloud_bitmaps`, the focals of
`bundle_adjust_point_subset_at_focals`, the candidates of
`add_image_to_tracks` and the image readings a save gathers -- or takes each
count and reports it under one lock, as `build_sift_files`, `check_mipmaps`
and `PhotographCache::get_many` do. `check_mipmaps` and `get_many` also report
the value `mipmaps_made` under that lock.

The collector records each event as it arrives, on whatever thread reports it,
so `collected()` is current while a call runs: a thread that echoes progress
every few seconds takes a new `Collected` each time. A reading copies the
counts, the status and the values under the collector's lock and shares the
phase log, which is copied once after each phase closes rather than by every
reading, so a reading takes under a microsecond however many phases have
closed. Every event the call reports takes the same lock, so a poller that
reads in a tight loop still costs a call that reports events rapidly: a call
reporting about nine hundred thousand events from one rayon worker took two to
five times as long under one.

### Cancellation and Ctrl+C

`cancel()` sets the operation's cancel flag, from any thread, and every binding
running under that `Progress` or a child of it stops at its next check and
raises `InterruptedError`. `check_cancel()` raises `InterruptedError` when the
flag is set, for a Python loop between binding calls. The flag stays set, as
Rust's `AtomicBool` does: a binding given a cancelled `Progress`, or a child of
one, raises `InterruptedError` without running, rather than leaving the refusal
to whether its kernel checks the flag, and a caller that wants to run again
makes a new `Progress`.

A binding call runs Python's signal handlers while it runs, with or without a
`Progress`, a `silenced` one included, as § "How a binding takes it" says: the
signal check is the binding's, not a report. A handler that raises,
`KeyboardInterrupt` for Ctrl+C, sets the cancel flag, and its exception is
raised from the binding once the call has returned, whatever the call
returned; so is an exception `on_event` raises during the call, after which no
more events are delivered.

## Python's own pipeline functions

A Python function that runs several binding calls as one operation does what
a Rust one does. It takes `progress: Progress | None = None`, runs each stage
in a phase of it, with a note where the stage has a result to report, and
passes the phase to the stage's binding, so the binding's phases and counts
nest under the stage. A remark worth keeping that belongs to no one stage is
an info message, formatted only when `progress.wants("info")`. It reports a
count of its own where it loops over items itself. With `progress=None` it
reports nothing.

- `embed_patches` in [`_embed_patches.py`](../src/sfmtool/_embed_patches.py)
  ([core/patch/sift-to-patch-reconstruction.md](core/patch/sift-to-patch-reconstruction.md#implementation-notes)):
  a phase per stage, named as `sfm embed-patches` prints it, such as
  `round 1/2: selecting views (280 pts)`; the normal step's phase notes how
  many normals it turned; each round's summary, its grazing drop and the
  self-similarity cull are info messages.
- `render_patches` in
  [`_patch_renderer.py`](../src/sfmtool/visualization/_patch_renderer.py)
  ([cli/visualization/render-patches-command.md § Output](cli/visualization/render-patches-command.md#output)):
  a phase per image, named by the image and noting `<n> patches -> <file>`
  once its file is written, the image's surface render under it, and a count
  of the `images` rendered.
- `undistort_reconstruction_images` in
  [`_undistort_images.py`](../src/sfmtool/_undistort_images.py)
  ([cli/image-processing/undistort-command.md § Implementation](cli/image-processing/undistort-command.md#implementation)):
  a phase per image, named by the image and noting
  `<w>x<h> -> <w>x<h> (<kept>/<total> features)` once its files are written,
  a count of the `images` undistorted, and the save of the output `.sfmr`
  under the same `Progress`. The output reconstruction is built under a
  silenced child, so that no other `images` count reaches the caller.
- `export_to_nerfstudio` in
  [`_to_nerfstudio.py`](../src/sfmtool/_to_nerfstudio.py)
  ([cli/colmap-interop/to-nerfstudio-command.md § 5](cli/colmap-interop/to-nerfstudio-command.md#5-image-placement-and-filenames)):
  a phase per image, named by the image, in which it is copied and its
  pyramid written, and a count of the `images` placed.

The command that calls one builds the `Progress` and prints from its
`on_event` handler. `_StageEcho` in
[`sfmtool._progress`](../src/sfmtool/_progress.py) is `sfm embed-patches`':
it prints each top-level phase's name as it starts, its time and note as it
ends and each top-level message, and from a thread of its own, every 5 s while
a stage runs, the newest count of the first unit the stage counts. A stage
that ends by an exception prints no time and no note, since it did not
finish: its phase still reports its `Leave`, from the `with` block's exit
while the exception is raised, so the handler tells that end by the
exception being handled (`sys.exception()`) differing from the one at the
stage's start. `sfm xform --fill-surface-gaps` prints its run's stages with
the same handler, made with `own_units`, so that the count line names the unit
the stage counts where `sfm embed-patches`' says `patches`; it ends the
handler's count with `stop()` when the run ends, since a run that an exception
ended reports no `Leave` of the stage it was in
([fill-surface-gaps-command.md](cli/reconstruction/xform/fill-surface-gaps-command.md)).
A command that calls one binding and prints its count on a timer reads
`progress.collected()` from a thread instead (`_poll_count` in the same
module), which starts no thread for a binding that runs on the calling thread.
`_poll_counts` does the same for a call that counts more than one unit: every
5 s it prints the newest count against its own total and in its own unit, so a
call that ends sooner prints nothing. `sfm xform
--classify-points-at-infinity` and `--select-points`, `sfm match`'s
`--cluster`, `--derive-pairs` and `--merge`, `sfm to-colmap-db`, `sfm solve`
from a `.matches` file and the COLMAP import's building of the reconstruction,
its dropping of repeat observations and its reclassification print those lines
to stdout, and `sfm analyze
--depth-reliability` and `sfm inspect` print them to stderr, so that their
reports on stdout hold no count line.

How a user of the command line asks for detail is an open question
(§ "Open questions").

## Rust side

### How a binding takes it

A binding declares `progress: Option<PyRef<'_, PyProgress>>`, default `None`,
as its last parameter, keyword-only where the parameters before it are, and
runs its core call through `progress::run`
([run.rs](../crates/sfmtool-py/src/progress/run.rs)):

```rust
pub(crate) enum Watch { AtEvents, Polled }

pub(crate) fn run<T: Send>(
    py: Python<'_>,
    progress: Option<&PyProgress>,
    watch: Watch,
    call: impl FnOnce(&Progress<'_>) -> T + Send,
) -> PyResult<T>;
```

```rust
let report = crate::progress::run(py, progress.as_deref(), Watch::AtEvents, |progress| {
    core_function(&inputs, progress)
})?; // the exception of a signal or event handler, else the call's result
let report = report.map_err(core_function_err)?;
```

`run` releases the GIL and runs `call` under a Rust `Progress` built from the
Python one (its sink, its cancel flag, its position and its detail), or, for
`None`, under one with a cancel flag of its own. It raises `RuntimeError` for a
`Phase` that is not open and `InterruptedError` for a cancelled `Progress`
before calling anything.

**What a detailed call's reads of photographs cost.** `run` runs `call`
under `sfmtool_core::camera::report_photograph_reads`, so a binding called
with a detailed `Progress` also reports, when its call returns, the sums of
its reads of photographs: an `Info` message, then `photograph reads` and
`photograph cache` as phases that have already run, at the depth of the
`Progress` it was given and after the call's own phases. `Collected.phases()`
lists them with the rows inside them, each with its summed time as `duration_s`,
its counts as `note`, and as `start_s` the time it was sent
([core/camera/photograph-cache.md](core/camera/photograph-cache.md) § "What
an operation's reads cost" lists the rows). A call that reads no photograph
reports neither, and a `Progress` without detail none of it.

**Which calls run on a thread of their own.** Starting a thread costs time a
short call should not pay, so `run` starts one only when the call has something
to deliver while it runs: when the `Progress` has a handler (`on_event`, or a
tapped child's function), or when the binding passes `Watch::Polled`, which is
for a call whose work runs on the rayon pool, whose workers cannot run signal
handlers. The calling thread first runs Python's signal handlers once, so
that a signal already pending stops the call before it starts; a short call
could otherwise finish its work, a save write its file, before the first wait
ends. The call then runs on a scoped thread, and the calling thread waits on a
queue `run` makes for that call (a mutex and a condition variable). It
wakes when events arrive or 50 ms pass, and each time it takes the GIL once,
runs Python's signal handlers and calls the handler with every queued event, in
order; when the call returns it delivers what is left. Every other call runs on
the calling thread with the GIL released, and its sink runs the signal handlers
at each event reported from the calling thread. It skips that at an event from
any other thread, where CPython runs no handler and taking the GIL would only
slow the workers. A call under a `silenced` `Progress` runs under the sink a
call given no `Progress` gets, which runs the signal handlers and keeps
nothing: the `Progress` reports nothing, as Rust's `silenced` does, but the
signal check is the binding's rather than a report. A panic on the call's
thread is resumed on the calling thread.

The bindings that pass `Watch::Polled` are `refine_normals`,
`expand_track_views`, `sfmtool.ops.run`, `find_nearby_tracks`,
`bundle_adjust_point_subset_at_focals`,
`PhotographCache.build_mipmaps`, `check_mipmaps`, `prune_mipmaps`,
`ImagePyramidSet.read`, `clusters_to_pair_matches`,
`refine_cluster_patches`, `PatchCloud`'s
`select_views`, `localize_keypoints`, `refine_keypoints`,
`validate_member_coherence`, `render_bitmaps` and `read_observations`,
`spawn_candidate_tracks`, `PerSphericalTileSourceStack.build_rotation_only`,
`refine_photometric_ransac`,
`render_consensus_atlas`, `DemoScene.render`, `reconstruction` and
`write_workspace`,
the k-d forests' `constellation_query` and `constellation_at_pixel`,
`sfmtool.bench.search_descriptors`,
`SfmrReconstruction`'s `read_texel_agreement`, `render_patch_surfaces`,
`drop_patch_surfaces`, `calibrate_colour_model`,
`calibrate_uncalibrated_images` and `save`, and `SiftWriteQueue`'s waits
(`join`, `join_oldest` and a `submit` that waits for room): their work runs
on the rayon pool, or, for
`prune_mipmaps`, walks directories for long stretches with nothing to report,
so with `Watch::AtEvents` Ctrl+C would wait for them. The photograph cache's
reads `read_level`, `read_tile` and `read_region` choose per call. A read the
cache answers from what it holds, its photograph's slot not being made and
reading its mipmap from files on disk or keeping every tile of its in-core
decode (`PhotographCache::reads_without_waiting`, which reads no file),
passes `Watch::AtEvents` and runs on the calling thread, since it is among the
shortest calls a binding makes and a thread would cost it more than the read.
Any other read may make a mipmap, decode the photograph whole or wait while
another thread of the process does either in the same cache, reporting
nothing while it waits, so it passes `Watch::Polled`, and a Ctrl+C during the
wait is answered within about 50 ms. The answer is the slot's state when
asked: when another thread starts a build of the same photograph just after,
the read waits for it on the calling thread and answers Ctrl+C once that
build ends, which is the worst case. `sfmtool.flow`'s `compute_optical_flow`,
`compute_optical_flow_with_init` and `compute_optical_flow_timed` choose by the
image's size: `Watch::AtEvents` up to 512 × 512 pixels, where the flow usually
takes less than one 50 ms wait and a thread would add up to a few times its own
time, and `Watch::Polled` above
([core/features/optical-flow.md](core/features/optical-flow.md#python-bindings)).
Every other binding passes
`Watch::AtEvents`.

The sink never calls Python, and takes the GIL only for that signal check: it
records each event in the collector and, when there is a handler, appends an
owned copy to the queue. A sink that called Python from a rayon worker would
take the GIL in the middle of parallel work once per event, so every worker
would wait for every other and for any Python thread holding the GIL.

### What the Python object holds

`Progress<'a>` borrows its sink and its cancel flag, so a Python object cannot
hold one. A `PyProgress` holds an `Arc` of what every child of its operation
shares (the cancel flag, the collector under its mutex, and the handler), where
its events go (the operation's sink, nowhere for `silenced`, or a tap's
function), its detail setting, and its `Position`, the depth and range
`sfmtool_progress::Progress::position` reads and `at` puts back. A `Phase`
holds its name and, once entered, an `OpenPhase`, the borrow-free half of a
Rust `Phase` guard that `Progress::enter` returns and `leave` closes; its
position is the `OpenPhase`'s. Each reporting method and each `run` builds a
`Progress<'_>` borrowing from the `Arc` for the length of the call, a child is
a new Python object over the same `Arc` at another position, and
`collected()` copies what the collector holds into a `Collected` that holds no
reference to it, except the closed phases: the collector keeps them in an
`Arc` that it replaces after a phase closes, and a `Collected` shares it.

Work that outlives the binding call that started it, such as the rayon task
of each save `SiftWriteQueue.submit` spawns, cannot hold a `Progress<'_>`
either. It holds a `HeldCancel`, which `PyProgress::held_cancel` makes: a
clone of the same `Arc`, through which the task builds a silenced `Progress`
cancelled by the operation's flag for the length of its own work. Such a task
reports nothing, since its events would reach no thread that could deliver
them; the binding reports for it from a later call on the calling thread, as
the queue's waits count the files saved. A binding that keeps a cancel flag
across calls when it is given no `Progress` makes a top `Progress` of its
own with `PyProgress::top`.

### Test support

`sfmtool.progress._replay(scripts, progress=None, *, on_pool=False,
watch="events", noop_sink=False)` runs a Rust function that reports each
script, a list of `Event`s and tuples such as `("sleep", 0.01)`, through `run`,
on the call's thread or as tasks on the rayon pool, checking the cancel flag
before each step; a `("wait_cancelled", seconds)` step waits until the call is
cancelled, which ends it, or until `seconds` have passed, when the call goes
on, so a test that cancels from `on_event` stops the call at a known step
however late the handler runs; `noop_sink=True` runs it
under a sink that does nothing, without `run`, to measure against ([replay.rs](../crates/sfmtool-py/src/progress/replay.rs)).
It is internal and exists for the tests below: it is what lets them drive `run`
without a real binding, and it lives in this module rather than a module of its
own because it is part of nothing else.

`sfmtool.progress._kernel_err_cases()` returns, for each error type the
bindings turn into an exception through `kernel_err`
([helpers.rs](../crates/sfmtool-py/src/helpers.rs)), each way that type
reports a cancel (its own `Cancelled` variant, a cancelled photograph read, or
a cancel in an error it wraps), a failed photograph read and a refusal of the
input, with the exception the bindings raise for it: `InterruptedError`,
`RuntimeError` and `ValueError`
([kernel_err_cases.rs](../crates/sfmtool-py/src/progress/kernel_err_cases.rs)).
It is internal, and exists because no binding call reaches its kernel's cancel
deterministically: one given a cancelled `Progress` refuses before the kernel
runs, and a cancel during a run races the kernel's own end.

## Cost

Measured by the two timing tests below on the development machine (Windows,
release build, at rest). Through the queue, a handler that does nothing
receives about 13 million events a second from one rayon worker, against about
38 million recorded by the collector alone with no handler, so the queue does
not limit a handler that does any work. `run` adds nothing measurable to a call
that returns at once on the calling thread, and about 70 µs when it starts a
scoped thread, which is what a call given a handler, or passed
`Watch::Polled`, pays: about two thirds of a read of a small photograph
already cached, which is why the photograph cache's reads that wait on
nothing run on the calling thread.

**The photograph reads**, measured with throwaway scripts on the same
machine. On the calling thread alone, a read that waits
while another thread of the process makes the same mipmap in the same cache
reports nothing while it waits, so it answered Ctrl+C only once that build
ended: 1.10 and 1.25 s after SIGINT with an 8000 × 6000 PNG, a wait that grows
with the build to tens of seconds for a large photograph. Under
`Watch::Polled` the same script answered 0.04 and 0.11 s after SIGINT, while
the other build ran on to 2.8 and 3.9 s. A read that makes the mipmap itself
stops at the end of the stage it is in on either path, since the build checks
for cancellation just after each stage's event: with a 12000 × 9000 JPEG that
cannot be read by region the longest stretch between two checks was the
0.97 s encode of the full-resolution `-mip0`, and SIGINT was answered in 0.1
to 0.4 s on either path; a stage grows with the photograph, so one of
65535 px a side can go tens of seconds between checks.
`PhotographCache::reads_without_waiting` costs about 0.3 µs (317 ns in a
release build, measured in a throwaway loop over a held slot). A cached read
of that photograph's level 6 took 51 µs on the calling thread with the check
and 48 µs without it, both noisy at a few µs, against 110 to 145 µs through a
thread of its own.

**A save's gather.** Under `Watch::Polled`, a SIGINT raised while a save
gathers its image readings had its handler run 59 to 60 ms after it, in three
runs of the test below, where the gather, decoding a 6000 × 4500 JPEG, went
on to about 0.29 s.

## Testing

[`tests/rust_bindings/progress/test_progress_rust_bindings.py`](../tests/rust_bindings/progress/test_progress_rust_bindings.py):

- The events of one call reach `on_event` in the order reported; those of
  several rayon workers all arrive, each worker's in its order; and they reach
  it on the thread that made the call, the main thread or another, while an
  event Python reports reaches it on the reporting thread.
- After each step of the viewer's
  [`live_state_readings.json`](../crates/sfmtool-progress/src/live_state_readings.json),
  reported through Python's own `Progress` and `Phase`, `Collected.count()`,
  `counts()`, `fraction()` and `status()` read what the viewer's collector reads
  after the same step; the same steps reported by one call read the same at the
  end.
- One `Collected` taken while a call reports from a rayon worker reads one
  moment.
- A split of a phase nests a call's events one depth deeper with fractions in
  the split's range; detail phases record only with detail on; the phase log
  keeps each closed phase with its note and messages and drops an abandoned
  one, and a reading has the phases closed by then and keeps them after
  another closes; a tapped child reports to its function until it forwards;
  a silenced child reports nothing and is still cancelled.
- `cancel()` from `on_event` or another thread stops a call, and a cancelled
  `Progress` does not run again; an exception from `on_event` stops the call
  and is raised from it; SIGINT raised during a call, on each path `run` takes
  and under a silenced `Progress`, stops the call promptly and has its
  handler's exception raised from it.
- A call on a thread of its own, made on a helper thread joined with a
  timeout, returns when it ends, so a wait that never ends fails rather than
  hangs the suite.
- Misuse raises a Python exception: a handler that is not callable, a level
  that is not a level, a `Phase` used outside its block, entered twice or left
  twice, and a malformed script.
- Two timing tests report the event throughput and the time `run` adds to a
  call that returns at once (§ "Cost"), asserting only loose bounds.

[`tests/test_sfmr_image_readings.py`](../tests/test_sfmr_image_readings.py)
has a Ctrl+C during a save's gather answered before the gather ends, and one
pending as the save starts answered before it reads an image, nothing written
either way. [`tests/test_progress.py`](../tests/test_progress.py) has
`_StageEcho`'s lines and their rate and the lines of `_poll_count` and
`_poll_counts`, and the tests of `embed_patches` and
`render_patches` read the phases, notes, messages and counts they report.

[`test_progress_registration.py`](../tests/rust_bindings/progress/test_progress_registration.py)
checks what the submodule registers.

## Non-goals

- **The long bindings that take no `progress`.** A binding of a long
  function that passes `Progress::none()` to its core call, such as
  `EditedReconstruction.bundle_adjust`, takes no `progress`.
  [STANDARDS.md § "Long-running functions take a Progress"](STANDARDS.md#long-running-functions-take-a-progress)
  asks each to take one, each in a change of its own, and the hygiene audit
  counts them.
- **`progress` on the warning bindings.** The three bindings that raise each
  warning message their call emits as a `UserWarning`
  ([gui/operation-progress.md § "Through the Python bindings"](gui/operation-progress.md#through-the-python-bindings))
  take no `progress`: the warnings are part of what they report to their
  caller.

## Open questions

- **How a user of the command line asks for detail.** No command passes
  `detailed=True`, and `sfm pick-images` and `sfm embed-patches` print no
  phase timings. The first command that wants them decides how they are asked
  for; one shape that matches the viewer's single switch is a global `sfm`
  option that each command passes into the `Progress` it builds.
