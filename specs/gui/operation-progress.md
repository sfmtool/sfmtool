# Operation progress: what a long computation tells its caller

A long-running function takes a `Progress`, the one parameter that carries what
it has to say and how it is told to stop: which stage it is in and what each
stage cost, a remark worth keeping, what it is doing at this instant, how far
along it is, and, in the other direction, stop. The viewer collects what comes
back, and an Action Log row expands to show it.

The parameter is its own crate,
[`crates/sfmtool-progress/src/lib.rs`](../../crates/sfmtool-progress/src/lib.rs),
which depends on nothing but `std`, so the file-format crates report through the
same type the algorithm crate does without depending on the algorithm crate.
`sfmtool-core` re-exports it as its own `progress` module and its four macros at
its own root, so `sfmtool_core::progress::Progress` and
`sfmtool_core::progress_info!` name what is in that crate.
The viewer's collector is
[`crates/sfm-explorer/src/progress.rs`](../../crates/sfm-explorer/src/progress.rs),
the panel is
[`crates/sfm-explorer/src/action_log/panel.rs`](../../crates/sfm-explorer/src/action_log/panel.rs),
and what an entry keeps is in
[`crates/sfm-explorer/src/action_log/mod.rs`](../../crates/sfm-explorer/src/action_log/mod.rs).
[action-log.md](action-log.md) is the log this hangs off and
[mcp-server.md](mcp-server.md) the endpoint that reads it back.

## What one number cannot say

`took` is the wall time between an action being recorded and the frame that
showed its result: the wait the person at the window actually sat through. It is
enough to notice that deleting a point costs six milliseconds while undoing back
across a bulk edit costs two and a half seconds. It is not enough to say *where*
those two and a half seconds went, which is the next question every time the
number is surprising, and answering it from outside the process means a
stopwatch and a guess about which of half a dozen candidate costs dominates.

A guess is worse than it sounds. Opening a 45 MB reconstruction costs 1.45 s, of
which reading the file is 141 ms and the GPU upload 434 ms; the remaining 868 ms
is the renderer coming up once at startup, charged to the first entry that
settles after it. The guess this displaced, written into the design before any
of it was measured, was that the unnamed time was the file being read.

So a kernel says five things, and they are one problem:

| | |
|---|---|
| which stage it is in, and what each stage cost | **phases** |
| a remark worth keeping | **messages** |
| what it is doing at this instant, replaced as it changes | **status** |
| how far along it is | **counts** |
| and, in the other direction: stop | **cancellation** |

All five are a channel between a long computation and whoever asked for it, and
one parameter carries all five, with a sixth thing beside them for a caller that
acts on what a kernel reached rather than shows it, a named number, the
**value** (§ "A value is not a message"): a `Progress` that every long function in
`sfmtool-core` accepts. The viewer collects what comes back and an Action Log
entry expands to show it. Running an operation off the GUI thread, so that a
panel can draw the same thing while it is still going, is
[background-tasks.md](background-tasks.md).

## The parameter

```rust
// sfmtool-core::progress

/// What a long computation tells its caller, and how it is told to stop.
///
/// `Copy`: a shared reference to the sink, a shared reference to the cancel
/// flag, a shared reference to the tally, the detail bit, the phase depth,
/// and the `(offset, extent)` of the range this call owns. It borrows nothing
/// from the `Progress` it came from, which is what lets a child outlive the
/// expression that made it.
#[derive(Clone, Copy)]
pub struct Progress<'a> { /* sink, cancel, tally, detail, depth, offset, extent */ }

impl Progress<'static> {
    /// Reports nothing, cancels never, detail off. What every call site that
    /// does not care passes, and what every existing call site becomes.
    pub const fn none() -> Self;
}

impl<'a> Progress<'a> {
    pub fn to(sink: &'a (dyn Fn(Event<'_>) + Sync)) -> Self;
    pub fn cancelled_by(self, flag: &'a AtomicBool) -> Self;
    pub fn detailed(self, on: bool) -> Self;
    /// The same cancel flag and tally and nothing else: reports nothing,
    /// detail off. What a kernel hands a nested call whose reports it does
    /// not pass on, such as each item of a parallel loop, so that the call
    /// still stops when the kernel is cancelled.
    pub fn silenced(&self) -> Progress<'a>;
    /// The same `Progress` carrying `tally`, the sums its operation keeps of
    /// work done too often to open a phase for each time (§ "A tally is not
    /// a phase").
    pub fn tallying(self, tally: &'a (dyn Any + Sync)) -> Self;
    /// The tally of type `T` it carries, if it carries one of that type.
    pub fn tally<T: Any>(&self) -> Option<&'a T>;

    /// Has the caller asked this to stop? One relaxed atomic load.
    ///
    /// For a loop that wants to stop and hand back what it has.
    pub fn is_cancelled(&self) -> bool;
    /// The same question in `?` form, which is how most callers should ask it:
    /// `progress.check_cancel()?;` propagates without anything to remember.
    pub fn check_cancel(&self) -> Result<(), Cancelled>;
    /// Whether detailed phases are being recorded, so a caller can skip
    /// building a note nobody will read.
    pub fn is_detailed(&self) -> bool;

    /// Whether anything is listening at this level, so a caller can skip work
    /// nobody will read. The `progress_info!` family checks this first.
    pub fn wants(&self, level: Level) -> bool;
    /// Append a line. Prefer the macros, which do not evaluate their arguments
    /// when nothing is listening.
    pub fn message(&self, level: Level, text: fmt::Arguments<'_>);
    /// Replace the one-line statement of what this call is doing right now.
    /// Not the viewport status line, which is the Action Log's newest entry.
    pub fn set_status_message(&self, text: fmt::Arguments<'_>);
    /// How far along, in this call's own unit. A known total also moves the
    /// bar, within this call's range (§ "Nesting").
    pub fn count(&self, done: u64, total: Option<u64>, unit: &str);
    /// Where this call has got to within its own range, 0..=1.
    pub fn set_fraction(&self, f: f32);
    /// A number this call reached, under the name its documentation gives it,
    /// for a caller that acts on it as the call runs (§ "A value is not a
    /// message").
    pub fn value(&self, name: &str, value: f64);

    /// Carve this call's range into N pieces, one per nested call, in
    /// proportion to `weights`. They are relative: normalised to their sum, so
    /// `[1.0, 9.0]` and `[0.1, 0.9]` are the same split (§ "Nesting").
    pub fn split<const N: usize>(&self, weights: [f32; N]) -> [Progress<'a>; N];
    /// The same for a number of pieces known only at run time, one per weight,
    /// by the same rules; `split` is written over it.
    pub fn split_weights(&self, weights: &[f32]) -> Vec<Progress<'a>>;
    /// N equal pieces, for a loop with a known trip count.
    pub fn split_evenly(&self, n: usize) -> impl Iterator<Item = Progress<'a>>;

    /// Open a phase. Always recorded; closes when the guard drops.
    pub fn phase(&self, name: &'a str) -> Phase<'a>;
    /// The same, recorded only when detail is on; inert otherwise.
    pub fn detail_phase(&self, name: &'a str) -> Phase<'a>;
    /// Report a phase that has already run: its `Enter`, whatever `inside`
    /// reports one depth deeper, and its `Leave` with `took` and `note`.
    pub fn report_phase(
        &self,
        name: &str,
        took: Duration,
        note: Option<fmt::Arguments<'_>>,
        inside: impl FnOnce(&Progress<'a>),
    );

    /// Where this stands in its operation: its depth and its range.
    pub fn position(&self) -> Position;
    /// The same sink, cancel flag and detail, standing at `position`.
    pub fn at(self, position: Position) -> Self;
    /// Open a phase as `phase` and `detail_phase` do, holding what closing it
    /// needs in a value that borrows nothing.
    pub fn enter(&self, name: &str) -> OpenPhase;
    pub fn enter_detail(&self, name: &str) -> OpenPhase;
}

/// A depth and a range, opaque: it comes only from a `Progress` that stood
/// there or from the phase it opened.
#[derive(Clone, Copy, PartialEq)]
pub struct Position { /* depth, offset, extent */ }

/// A phase `enter` opened, which closes in another call than the one that
/// opened it. Dropping it without `leave` abandons it, as `Phase::cancel` does.
pub struct OpenPhase { /* the opener's position, the start, the note */ }

impl OpenPhase {
    /// Where whatever runs inside it reports: one depth deeper, or the
    /// opener's own position when it is not recording.
    pub fn position(&self) -> Position;
    pub fn note(&mut self, note: fmt::Arguments<'_>);
    pub fn is_recording(&self) -> bool;
    /// Send its `Leave`, named `name`, to `progress`'s sink.
    pub fn leave(self, progress: &Progress<'_>, name: &str);
}

/// An open phase, and the `Progress` for whatever runs inside it.
///
/// Derefs to a `Progress` one depth deeper, over the same range and the same
/// sink, so a nested call is `inner(&p)?` and its phases nest under this one
/// without anything being passed but the guard.
pub struct Phase<'a> { /* the child Progress, the name, an OpenPhase */ }

impl<'a> std::ops::Deref for Phase<'a> {
    type Target = Progress<'a>;
}

impl Phase<'_> {
    /// Say what this phase did, for the column beside its time: `reused`,
    /// `46 231 points`. Prefer `progress_note!`, which does not evaluate its
    /// arguments for a phase that is not recording.
    pub fn note(&mut self, note: fmt::Arguments<'_>);
    /// Whether this guard will record anything at all.
    pub fn is_recording(&self) -> bool;
    /// Drop the guard without recording: the phase did not run.
    pub fn cancel(self);
}
```

`Progress` is `Sync` and `Copy`, and is taken by `&`, never by `&mut`. All
three are load-bearing: `Sync` so a rayon closure can capture it (§ "Why a
parameter"), `Copy` so a child costs nothing and borrows nothing (§ "Nesting"),
and `&` so it never conflicts with another borrow (§ "In the viewer").

```rust
pub enum Event<'a> {
    /// A phase opened. What a live panel needs to mark the stage that is
    /// running before it is over.
    Enter { phase: &'a str, depth: u8 },
    /// A phase closed, with what it cost.
    Leave { phase: &'a str, depth: u8, took: Duration, note: Option<&'a str> },
    /// Something worth reading, in words. Appends.
    Message { level: Level, depth: u8, text: &'a str },
    /// What the operation is doing right now. Replaces whatever it last said,
    /// and is never kept in the Action Log entry.
    Status { text: &'a str },
    /// How far along, in the reporting call's own unit: what the panel prints
    /// in words, `(7, Some(20), "iteration")`.
    Count { done: u64, total: Option<u64>, unit: &'a str },
    /// Where the bar sits, already mapped out of the reporting call's range
    /// into the whole operation's, and already clamped monotone.
    Fraction { of_whole: f32 },
    /// A number the computation reached, named by the kernel that reports it,
    /// for a caller that acts on it. A collector that compares nothing ignores
    /// it.
    Value { name: &'a str, value: f64 },
}

pub enum Level { Info, Warn }

/// The caller asked the operation to stop. Each kernel error type carries it,
/// as a variant or a `From`, so `?` propagates a cancellation like any failure.
pub struct Cancelled;

/// A sink that keeps every phase one call opened and closed, for a caller
/// that wants the list afterwards: `record` takes each event, `phases` gives
/// the closed ones in the order entered.
pub struct PhaseLog { /* the moment it was made, and its slots */ }
pub struct LoggedPhase {
    pub name: String,
    pub depth: u8,
    pub note: Option<String>,
    pub start: Duration, // when its Enter arrived, from the log's making
    pub took: Duration,  // its Leave's duration
    pub messages: Vec<(Level, String)>,
}

/// What a collector keeps of what an operation is doing now and how far along
/// it is (§ "In the viewer"): `record` takes each event; `status`, `count`,
/// `counts` and `fraction` read it.
pub struct LiveState { /* the open stages, the counts, the fraction, the status */ }
pub struct Count { pub done: u64, pub total: Option<u64>, pub unit: String }
pub struct StageCount { pub count: Count, pub under_way: bool }
```

A `Phase` guard borrows its sink, so a caller that opens a phase in one call
and closes it in another, or keeps a child's place between calls, cannot hold
one. `position`, `at` and `enter` serve that caller: it keeps a `Position` or
an `OpenPhase`, neither of which borrows anything, and builds a `Progress`
standing at the position each time it reports. A `Phase` is that same
`OpenPhase` held beside its name and the `Progress` it derefs to, and its
`Drop` is `leave`. The Python binding is the caller they exist for
([python-progress.md](../python-progress.md)), as `split_weights` is for a
split whose weights arrive as a list.

An event's text and names (a phase's name, a count's unit, a value's name) are
borrowed for the event's lifetime, which is the sink call: a sink that keeps
one past the call copies it, and a sink that keeps nothing copies nothing. So a
name need not be a literal: a name from Python is not, and keeping each one for
the life of the process, as a `'static` name would need, would tie it to the
process rather than to the `Progress` it was reported through. A phase's name
lives as long as the `Progress`'s sink, since the `Phase` guard holds it until
it drops and sends it again in the `Leave`; a count's unit and a value's name
live for the call that reports them. The collectors that keep names copy them
where they keep them: `PhaseLog` once per phase entered; the viewer's collector
(§ "In the viewer") once per phase entered, for the transcript, twice more the
first time a folded row is claimed, for the row and its fold key, and a count's
unit twice per count, for the newest count and the stage's count.

`PhaseLog` ([phase_log.rs](../../crates/sfmtool-progress/src/phase_log.rs))
gives a phase a slot when its `Enter` arrives, the slot open at its depth, and
fills it from its `Leave`, so a phase always comes before the phases inside it
and its start is the enter's. A message goes to the phase open one depth above
it. One slot per depth is what a call reporting from one thread at a time
needs; it is not a collector for phases opened concurrently at one depth. The
Python bindings use it to hand a step's phases back
([python-bindings.md](../python-bindings.md)).

A caller that wants nothing passes `&Progress::none()`, whose every method is a
branch on a null sink. That is what makes this affordable to put on functions
that are sometimes called in a loop by other kernels, and it is what every
existing call site becomes: one token, no behaviour change.

### Why a parameter

The alternative is an ambient collector, a thread-local the way `tracing` spans
work, with nothing threaded through any signature. It does not survive contact
with this codebase:

- **rayon.** These kernels are rayon-parallel, and a rayon worker has its own
  thread-locals. Work-stealing means the calling thread runs some of the work
  and the pool runs the rest, so an ambient collector would capture a
  nondeterministic subset, which is worse than capturing nothing. This is
  exactly why the existing `prof` modules accumulate into process-global atomics
  and report thread-summed CPU time: they had this problem and solved it by
  giving up per-call attribution. A `Sync` parameter captured by the closure
  does not have the problem at all.
- **Per-call attribution.** A process-global counter cannot say what *one*
  one photometric step cost. A parameter is per call by construction, and the
  question the Action Log asks is always about one call.
- **Worker threads.** Long operations move off the GUI thread
  ([background-tasks.md](background-tasks.md)). An ambient
  collector would leave the worker's phases in the worker's thread-local, to be
  drained and shipped back over a channel. A shared sink is written to directly,
  and there is nothing to ship.
- **Tests.** Rust runs tests across threads. A thread-local collector is global
  state that mostly works, until a test spawns a thread.
- **`sfmtool-core` has no logging dependency**, deliberately: no `log`, no
  `tracing`, no terminal crate. `Progress` keeps it that way, because it is not
  a logging facade that decides where output goes. It is a parameter, and the
  caller decides. The viewer routes it to a panel, a command-line run routes it
  to stderr, a test routes it to a `Vec`.

The cost is real and worth stating plainly: **it is viral.** Seven `prof`
modules and some twenty-five gate sites convert, and every function in each call
chain grows a parameter. It goes in as a parameter of its own rather than as a
field of the options struct a top-level entry point already takes, for two
reasons. An options struct says what a call is allowed to move and how hard it
should try, which a reporting channel is not; and a `BundleAdjustOptions<'a>`
would carry that lifetime into `Default`, into every construction site, into the
viewer signatures that name it, and across the binding boundary. One rule for
every function in the chain is also easier to follow than two.

### Through the Python bindings

`sfmtool-py` re-exports many of the functions that take this parameter.
`sfmtool.progress.Progress` is the Python binding of the whole type
([python-progress.md](../python-progress.md)): a Python caller makes one, with
a function to receive every event, reports into it and makes children of it as
Rust code does, and reads what its collector kept, a `LiveState` and a phase
log, while a call runs and after it. A Python sink called from the reporting
thread would take the GIL from inside a rayon region once per report, so the
binding's sink never calls Python: it queues each event, and the thread that
made the call delivers them.

A binding that reports progress takes one as `progress`, default `None`, which
is `Progress::none()`, and runs its call under it; python-progress.md lists
them. Of the others, three keep the text of each warning message their call
emits and raise it as a `UserWarning` after the call, since the warnings are
part of what they report to their caller, and the rest pass
`Progress::none()`.

### Precedent

This is the shape numerical libraries have converged on. Ceres Solver takes an
`IterationCallback` returning `SOLVER_CONTINUE`, `SOLVER_ABORT` or
`SOLVER_TERMINATE_SUCCESSFULLY`, which is how COLMAP drives progress and abort
through a bundle adjustment. libgit2 takes `transfer_progress`, a callback that
returns `false` to cancel. FFmpeg takes `AVIOInterruptCB`, which aborts on a
nonzero return. In Rust the two halves are usually separate crates, none
dominant: `cancellation` and `tokio_util::sync::CancellationToken` for the stop
signal, `indicatif` for progress, which is a terminal renderer and so belongs
nowhere near a kernel. One small local type costs less than two dependencies
that each solve half of it.

The range-splitting in § "Nesting" has its own precedent, and an older one.
Eclipse's `SubMonitor` is the refined version: a parent allocates ticks, a
child consumes them through `split`, and a child cannot overrun its allocation,
which is what makes the top-level bar monotone no matter how the nested calls
behave. Rust's `yield-progress` carries the same idea for async tasks. The
design below is that idea with the async removed.

The closest thing to the whole of this design is `frantic::logging` in
[aws/thinkbox-library](https://github.com/aws/thinkbox-library), which carries a
`progress_logger` passed to the work, a `null_progress_logger` for callers that
do not care, `push_progress` / `pop_progress` with an RAII tracker for nesting,
a `set_title` line separate from the log streams, cancellation that cannot be
forgotten, and level-filtered macros that decline to evaluate their arguments.
Three of those shaped what is written here. Its one piece not adopted is the
ambient `FF_GLOBAL_PROGRESS()`, offered for code too deep to thread the
parameter through: its own `isThreadSafe` flag is the argument against it here,
since the state that flag guards is a push/pop stack and every kernel below this
is rayon-parallel.

## Nesting

An algorithm is a sequence of steps, each a different nested call, and the two
things a `Progress` carries nest differently.

**A phase is about time already spent**, so it composes by addition: a child's
cost is part of its parent's, to any depth. What has to be arranged is that a
phase knows it is inside another one, and the guard is what arranges it:

```rust
let mut p = progress.phase("solve");
linearise(&p)?;                  // its phases open at depth + 1
p.note(format_args!("{iters} iterations"));
```

`Phase` derefs to a `Progress` one depth deeper over the same range, so a nested
call takes `&p` and reports underneath without being told anything. **The depth
is carried in the value, never counted at the sink**, and that is not a detail:
a collector counting `Enter` and `Leave` would be wrong the moment two rayon
threads interleave, which is the same failure the parameter exists to avoid, on
the other axis.

A phase and a split are independent. A phase narrows the depth and keeps the
range; a split narrows the range and keeps the depth. Either may contain the
other.

**A fraction is about work remaining, and it does not compose by addition.** If
every nested call reported 0 to 1 on its own terms, a resection's bar
would run to full during `materialise`, snap back to zero for `solve`, and do it
again for the row map. So a caller **carves a share of its own range** for each
child, and the child reports within that share without ever learning it is a
child:

```rust
fn resect(recon: &R, opts: &O, progress: &Progress) -> Result<…> {
    let [p_mat, p_solve, p_map] = progress.split([0.05, 0.90, 0.05]);
    let value = materialize(recon, &p_mat);
    let solved = solve(&value, opts, &p_solve)?;   // its 0..1 lands in 0.05..0.95
    let map = RowMap::by_scan(&value, &solved, &p_map)?;
    …
}
```

`Progress<'a>` is `Copy` -- two shared references, a bool and two `f32` -- so a
child is a value carrying the same sink with a narrowed `(offset, extent)`. It
borrows nothing from its parent, which is what keeps the lifetimes trivial and
lets a child outlive the expression that made it.

Splitting up front, rather than allocating incrementally as work is finished,
puts the weights on one line where they can be read and argued with, and removes
the mutable allocation cursor that would otherwise fight `&self`.

**A call whose stages are decided as it runs splits what is left at each one.**
[`find_nearby_tracks`](../core/bench/nearby-tracks.md) learns which of its
stages run only on the way: its sources stop once they have found enough, and a
later stage runs only when their answer leaves something open. Shares split up
front would leave a gap for each stage that did not run, which the bar would
jump over. So before each stage it splits the range that is left into the
stage's own share and the rest, weighted by the stages that may still follow,
and the next stage does the same with that rest: what a stage that does not run
would have had goes to the ones after it. The weights are still constants in
one place, and each split is a value, so nothing is mutated through `&self`.

**Monotonicity has two guarantees, and the second does not trust the first.** A
child's range is a subinterval of its parent's, so a child cannot move the
global fraction outside its own slice however wrong its arithmetic is; and the
collector clamps what it reports to the greatest fraction seen so far in this
operation. A kernel reporting nonsense can stall the bar; it cannot run it
backwards.

`count(done, Some(total))` sets the fraction within the reporting call's range
as well as emitting the words, so the deepest call that knows a total is what
drives the bar, and everything above it only decides how much of the bar that
call owns. `count(done, None)` reports a number and moves nothing.

**The counts one call reports arrive in increasing order.** Nothing clamps a
count as the fraction is clamped, and a panel shows the newest count it was
sent, so a loop whose items finish on several threads takes each count and
reports it under one lock, or drops a report smaller than one already made.
A thread that took its count with an atomic increment and reported it after
another thread reported a larger one would leave the panel at `1 of 2` once
both items were done.

### What the weights are, and are not

They are constants, chosen by whoever wrote the call, and they are an estimate
of how the time divides. That is in tension with the rule that the viewer never
shows a synthesised percentage
([background-tasks.md](background-tasks.md)), so the bar is held
to what it can honestly claim:

- **A stage that reports nothing advances the bar when it ends only if its
  caller says so.** The end of a phase moves nothing: a phase and a split are
  independent, so a phase can close on a range that later stages still share.
  The caller that split the range calls `set_fraction(1.0)` on the silent
  stage's share once the stage has returned, and the bar then steps to the end
  of that share, because something did finish. Without that call the bar stands
  still until a later stage reports.
- **Smooth movement happens only where a call actually reports counts.** Nothing
  interpolates across a stage that is silent.
- **If nothing underneath reports at all, nothing is measured**, and there is only a band that
  slides along the task's line in the Background Tasks panel and
  the name of the open phase.

So the bar is a statement about how much of the work is behind you, never a
prediction of when it will end, and a weight that is wrong makes it uneven
rather than untrue.

### Two rules of scale

**Split for stages, not for items.** A handful of distinct steps get a `split`;
a loop over 105 000 clusters reports `count(i, Some(n))` from inside the loop.
Splitting per item would mean a range per item and a report per item, which is
the wrong shape and the wrong cost.

**A fraction is a sample, not an event.** These loops run to the order of 10^8
objective evaluations, and the bar has a few hundred pixels, so the collector
keeps only the newest fraction a call reported and nothing accumulates: there is
no backlog to coalesce and no rate to limit. Phases and messages are events and
are all kept, up to `DETAIL_EVENTS`.

## Two levels

**Overview is always on and is a coverage requirement.** Every operation the
Action Log can record that can exceed a frame's budget names its stages: a file
opening, every bulk edit, every history step, the uploads, the render, the
resection and the alignment. The Image Detail panel's photograph decode is not one
of them: it runs on the rayon pool, off every frame, and reports no phases
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)). The point of
the level is that the first question is never unanswerable. When a row says
2.4 s, expanding it says which stage that was, without anybody having had to
predict in advance that this would be the slow row.

The cost is two clock reads per phase and a handful of phases per operation,
which is why it can be a requirement rather than a budget. Instrumentation
anyone has to remember to switch on is instrumentation that is off when the
surprising thing happens, and the surprising thing is rarely reproducible on
demand.

**Detail is a switch, off by default**, thrown from the window or over MCP
(§ "Turning on detail"). It adds the phases too fine to carry always: the stages
inside a kernel, the sub-steps of an upload, the per-stage counts. A
`detail_phase` on a `Progress` with detail off is inert, which is what makes it
affordable to leave the call sites in place.

**The level rides on the `Progress`**, not in a global. The viewer sets it from
the checkbox when it builds the `Progress` for an operation, so two callers in
one process can legitimately differ and nothing has to be reset. It is not read
from the environment: [`SFMTOOL_PROFILE`](../core/README.md#phase-timing-with-sfmtool_profile) still means what it has always meant,
which is the `prof` modules below.

The existing `prof` modules and their stderr batch summaries are untouched and
keep their own `SFMTOOL_PROFILE` gate. They answer a different question, over a
whole batch rather than one call, they are the only reader of that variable, and
converting them is § "Non-goals".

## Messages are the logging

A kernel that wants to say something says it through a macro:

```rust
progress_warn!(progress, "{dropped} views below the ZNCC floor");
progress_info!(progress, "{images} images, {points} points, {obs} observations");
progress_status!(progress, "{}", image.name);      // replaces
progress_note!(phase, "{packed} tiles");           // onto an open phase
```

**Macros rather than plain calls, because a method cannot decline to evaluate
its arguments.** `message(level, format_args!(…))` defers the *formatting*, but
`format_args!` still evaluates what it interpolates, so a message built from a
function call pays for that call even when nobody is listening. Each macro
expands to a `progress.wants(level)` test around the call, which is the same
reason `log::info!` and frantic's `FF_LOG` are macros. The method stays public
for a caller that has already checked.

A message carries the depth of the phase it was emitted inside, so it nests
under that phase when displayed.

### Status is not a message

`progress_status!(progress, "{}", name)` sets a single line saying what the call
is doing **now**, replacing whatever it last said. That is a different thing
from a message, which appends and is kept:

- A loop over 85 images wants the panel to read `dino_dog_toy_42.jpg` and then
  `dino_dog_toy_43.jpg`. As messages that is 85 lines of scrollback nobody
  wants; as a status it is one line that changes.
- `count` gives the panel the numbers, `42 of 85`; the status gives it the name.
  Neither is derivable from the other.

An empty text takes the last status back, for a call whose status would not hold for what
the operation does next.

A status is live state, so it is **not** kept in the Action Log entry: by the
time the entry exists the answer is "finished". Its reader is a panel drawing an
operation while it runs, which is why the collector keeps the newest one and no
entry does.

A **synchronous** operation therefore has nowhere to put a status, which costs
nothing: it holds the GUI thread, so nothing could have drawn one anyway. The
bundle adjustment no longer holds it
([background-tasks.md](background-tasks.md)),
so a status it set could be drawn today, and it sets none; the panel that would
draw one is the part of that draft still unbuilt. Status is worth setting in the
kernels a background task reaches, and harmless everywhere else.

It is also not the viewport status line, which stays what it is, the newest
Action Log entry ([action-log.md](action-log.md)).

### A value is not a message

`progress.value("cost", c)` hands the caller a number the call has already
computed, under a name the kernel documents with its units and when it is
reported. Its reader is code, not a person: a caller that compares two solves of
a bundle adjustment as they run reads the cost each LM iteration ends at
([../core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md)),
and the scanlines race's measurement records the two solves' trajectories that
way ([../core/reconstruction/bundle-adjust-measurements.md](../core/reconstruction/bundle-adjust-measurements.md)).
A message would carry the number as text, to be formatted and parsed back, and
a collector that keeps messages would keep one line per iteration. An observer
argument on the bundle-adjustment kernel would have to be passed at each of
its several dozen call sites. The viewer's
collector and `PhaseLog` ignore values. With nothing listening, `value` is one
branch on a null sink; its argument is evaluated either way, so a kernel reports
only numbers it computes anyway.

### A tally is not a phase

Some work is done too often to open a phase for each time: a kernel reads a
photograph thousands of times from inside its parallel loops, and a phase for
each read would be thousands of rows opened at one depth from every worker
thread, which `PhaseLog` cannot hold apart (§ "The parameter"). Such work
is summed instead, and the sums reported once.

`progress.tallying(&tally)` gives a `Progress` that carries a reference to
the sums, and every `Progress` made from it carries the same one: a phase, a
split, a `tapped` copy and a `silenced` one, since work done under a silenced
`Progress` is still the operation's. The code that does the work asks
`progress.tally::<T>()` for the sums by their type and adds to them. The type
belongs to that code, so `sfmtool-progress` knows nothing of what it holds and
stays `std` alone. When the operation ends, whoever attached the tally reads
it and reports the sums as phases that have already run, with
`report_phase(name, took, note, inside)`: a collector shows them as it shows
any phase, nested where they are reported, with the summed time in the time
column and the counts in the note.

A tally is attached only where it will be read, which is a detailed run. With
none attached the work's test for one is a branch on a null reference: no
clock read, no allocation, no atomic write. The cost with one attached is the
tally's own.

The alternatives each put the sums somewhere the reads cannot attribute them
from. A count in a process global cannot say what one operation cost. A
thread-local sees a nondeterministic part of a rayon loop (§ "Why a
parameter"). An event per read (a `value`, say) is a call into the sink per
read, which in the viewer's collector and the Python one is a lock every
worker thread takes thousands of times. A second parameter beside the
`Progress` on every function between the operation and the read is what the
`Progress` exists to avoid.

The one tally there is sums an operation's reads of photographs,
`PhotographReadTotals`: the render entry points' reads by how each reached its
pixels, and the photograph cache's kept tiles, tile misses and whole decodes
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)
§ "What an operation's reads cost" lists the rows, their notes and their
units). `sfmtool_core::camera::report_photograph_reads` attaches it for a
detailed `Progress` and reports it when the operation returns: `photograph
reads` and `photograph cache`, after the operation's own phases and at their
depth, behind an `Info` message saying that the times are wall times summed
over every read on every worker thread. The viewer's worker runs every
background operation under it ([background-tasks.md](background-tasks.md)),
so with *Detailed timing* on the Action Log shows the two rows at the foot of
any operation that read a photograph; the Python bindings run every call
under it ([python-progress.md](../python-progress.md)). The times are sums
over threads, as the stage totals of Refine All Normals are
([../core/bench/refine-normals.md](../core/bench/refine-normals.md)
§ "Stages and progress"): with reads on every thread at once they exceed the
operation's own time, by up to the thread count, and `Collected.phases()`
gives each row the `start_s` at which it was sent rather than a time it ran.

### Where a message ends up

The caller's choice, and the viewer makes three:

- **The Background panel** shows the newest messages of the operation that is
  running, under its phase table, which is the whole point of being able to say
  something mid-computation.
- **The Action Log entry** keeps them as part of its detail, interleaved with
  the phases in the order they happened, so an expanded entry reads as a short
  transcript of the operation rather than a table of numbers.
- **The `log` crate**, mirrored as `log::info!` or `log::warn!` under the target
  `sfm_explorer::progress`, exactly as Action Log entries are already mirrored
  under `sfm_explorer::action_log`. A `RUST_LOG` capture of a session therefore
  carries the same stream, and this is the piece that makes the messages useful
  outside the window.

Two rules keep this from becoming a firehose. **A message is never per item**: a
message per point or per observation is a counter, and counters are what `count`
is for, or a status if it is a name rather than a number. And an entry keeps at
most `DETAIL_EVENTS` events in total, phases and messages together, past which
the remainder is dropped and a final line says how many.

## What the user sees

### The toggle column

The Action Log row gains a leading column one glyph wide, before the time:

```
  14:09:19  User      6.2 ms  Deleted point 29429 in guard (v2 → v3)
+ 14:09:22  MCP        2.4 s  Undo: Resected dino_dog_toy_09.jpg (v3 → v2)
  14:09:24  MCP      <1 ms    get_reconstruction_history guard
```

`+` marks an entry that carries detail, `-` one that is expanded, and a blank
one that carries none. Clicking the toggle, or the row's time, expands it in
place:

```
- 14:09:22  MCP        2.4 s  Undo: Resected dino_dog_toy_09.jpg (v3 → v2)
                      4.1 ms  undo
                      0.3 ms    history step
                      3.8 ms    selection follow
                      2.1 ms  elsewhere
                              ------------------------------------------------
                   2353.8 ms  overhead: uploading and drawing
                   1874.2 ms    uploads
                   1203.4 ms      points
                      <1 ms      thumbnails  reused
                    502.1 ms      patch atlas
                      1.1 ms      deleted mask
                    167.6 ms      track rays
                    412.0 ms    scene render
                     67.6 ms    egui pass
```

and with detail on, a bundle adjustment reads as a transcript:

```
- 14:12:03  User      41.7 s  Bundle adjusted guard: 85 images, 44 912 points, …
                    412.0 ms  materialise
                    208.4 ms  gather arrays
                              • 85 images, 44 912 points, 198 331 observations
                    301.7 ms  residuals before
                              • median 1.104 px over 198 331 observations
                     40.3 s   solve
                              • 3 rounds, trim 50/12/4 px
                     40.2 s     round x3
            94.4 s   12.1 s       linearise x180
           201.7 s   26.4 s       normal equations x180
                      1.7 s       damping ladder x180
                              • median 0.318 px over 198 331 observations
                     71.3 ms  write back
                    302.1 ms  push version
                      8.4 ms  elsewhere
```

A detail line is a **row of the same height as any other**. Its cost sits in the
same right-aligned column the entry's own cost sits in, so every stage lines up
under the number it is a breakdown of, and the two-space-per-level indent falls
on the name instead. A stage that ran more than once under its parent carries
its count after the name (`linearise x180`), and one that ran once carries none.
A `cpu` figure, where a stage reports one, is right-aligned in the space the
time and actor columns leave blank, immediately left of the cost. A message is
marked `•` for `Info` and `!` for `Warn`, the latter in `error_fg_color`.
Expansion inserts rows rather than making one row tall,
which is what keeps the list virtualized on a uniform row height and ten
thousand entries free to scroll.

A phase that cost under a millisecond reads `<1 ms`, the same spelling the entry
column it breaks down uses, rather than one of its own. What tells a phase that
was skipped from one that was merely fast is its note, `reused` being the common
case and the useful one.

Expansion is per entry and survives new entries arriving and the panel being
docked elsewhere. **Clear** collapses everything, because the entries it was
holding are gone. **Copy** writes the detail of expanded entries, indented under
them, and nothing for collapsed ones.

### The line that makes it add up

`elsewhere` is the entry's `took` minus the sum of its top-level wall-clock
phases. It is never nested, and it is the reason the breakdown can be trusted:
an expanded entry reconciles with the number in its own cost column by
construction, so a phase nobody has instrumented shows up as a gap rather than
as silence. When `elsewhere` dominates, the interesting work has no name yet,
and the panel says so instead of implying the named phases are the whole story.

It closes the **operation's** account rather than the entry's, so it sits above
the rule and the overhead sits below it. Unnamed time is work the operation did
and nobody has instrumented, which is a gap somebody can close; the overhead is
not the operation's to answer for at all.

`cpu` columns are excluded from that arithmetic. A kernel that reports
thread-summed CPU time alongside its wall time can show eight seconds of CPU
inside one second of wall, and folding that into a wall-clock total would be
lying about the sum.

No kernel reports one yet: the column is drawn, the wire carries it and
`elsewhere` excludes it, and every figure is absent until a stage measures
thread-summed time and says so. It is here because the exclusion rule has to be
settled before the first stage does, not after.

### Turning on detail

A **Detailed timing** checkbox in the Action Log toolbar, beside **Latest**,
**Copy** and **Clear**: it is where the detail is read, which is where somebody
decides they want more of it. Ticking it records a `Display` entry like any
other control, so the log says when the level changed and who changed it.

It takes effect on the next operation. Nothing already recorded is re-timed, and
an entry keeps the detail it was recorded with: turning detail on does not
retroactively fill a row in, and turning it off does not strip one.

## In the viewer

The sink is a **collector**, and the viewer has two.

```rust
/// Somewhere for events to land. Shared, never borrowed mutably.
pub(crate) struct Collector { /* Mutex: the rows, the transcript, the open phases, a LiveState */ }

impl Collector {
    pub(crate) fn progress(&self) -> Progress<'_>;
    /// Time a phase of the viewer's own work.
    pub(crate) fn phase(&self, name: &'static str) -> Phase<'_>;
    pub(crate) fn take(&self) -> Vec<Detail>;
    /// The same rows, copied rather than taken, for a panel drawing an
    /// operation that is still reporting.
    pub(crate) fn live(&self) -> Live;
    /// The newest of each, which no entry keeps (§ "Status is not a message").
    pub(crate) fn status(&self) -> Option<String>;
    pub(crate) fn count(&self) -> Option<Count>;
    pub(crate) fn fraction(&self) -> Option<f32>;
    /// The newest count of each stage still open that reported one,
    /// outermost first; none where none is open. Each
    /// with `under_way`, whether a stage is open inside the one that
    /// reported it.
    pub(crate) fn counts(&self) -> Vec<StageCount>;
}
```

**A count belongs to the stage that was innermost when it arrived**, and
`counts` keeps one per such stage while it is open. A nested loop counts at each
level: a bundle adjustment reports its rounds from the solve and its iterations
from inside each round, so the newest count alone is the iteration and says
nothing about the round. `counts` answers with both, `[round 4/9, iteration
4/60]`, and drops a stage's count when the stage closes, so a finished round's
iteration count does not stand beside the next round's. `Event::Count` carries
no depth of its own: the stack of open stages, followed from the `Enter` and
`Leave` events by depth, is what places it, and a stage is named by its run, a
number given to each phase entered, which no later run reuses. Where no stage
that counted is still open, `counts` is empty, so a closed stage's count does
not stand beside a later stage that has not counted: Find Nearby Tracks counts
its images in its `guided` phase and then runs `depth layers` without a count,
and its title line shows no count through the depth layers rather than the
`image 84/84` that would read as theirs. The newest
count of any stage is what `count` returns and what the wire's `progress`
carries. Nothing in the kernels changes
for this: each loop already reports its own count through the `Progress` it was
handed.

The status, the counts and the fraction are a `LiveState`
([live_state.rs](../../crates/sfmtool-progress/src/live_state.rs)), which the
collector feeds every event and reads them from. It is in `sfmtool-progress`
rather than in the viewer because the Python binding's collector keeps the same
readings ([python-progress.md](../python-progress.md)), and one type keeps them
from drifting apart. Beside it,
[`live_state_readings.json`](../../crates/sfmtool-progress/src/live_state_readings.json)
lists a sequence of steps with what a collector reads after each; the
viewer's collector test and the Python binding's test both run it.

The counts stay as reported, the units done. `under_way` is true while a stage
opened after the counting stage's run is still open, which on the nested stack
means one open inside it: during the fifth round the solve's `round 4/9` is
under way, and between rounds it is not. The Background Tasks title line reads
an outer count that is under way as the unit in progress, `round 5/9`, and the
innermost as reported ([background-tasks.md](background-tasks.md) § "A line per
queue, and one phase list"); the collector itself does not add the one.

`live` differs from `take` in two ways, and both are about watching rather than
reading afterwards.

**A phase that has not closed carries the time it has been open**, so a stage
forty seconds into a run says forty seconds rather than nothing. The collector
times the open run itself, because the guard that would report it is on the
other side of the sink and has not returned. `Live` also names which rows are
open, outermost first; the last of them is the stage the operation is actually
in.

**Nothing is folded.** The collector keeps the unfolded sequence beside the
folded rows: one row per run of a phase and one per message, in the order they
happened, each with the cost that run took and the note that run gave. The entry
folds (§ "Repeated phases fold") because the question it answers afterwards is
where the time went, and a transcript of five hundred and forty `linearise` rows
is no answer to that. A reader watching is asking a different question, and a
summary of something they can watch unfold tells them less than the thing
itself. The two are one collector answering two questions, and the entry remains
the summary of exactly what the panel showed: every run counted in the row it
folds into, and the costs adding up.

`status`, `counts` and `fraction` are read by the Background panel
([background-tasks.md](background-tasks.md)),
which is the reader they were collected for. They were collected before it
existed: a status that only reached a panel would have had to be invented at the
same time as the panel, and the rule that says an entry never keeps one
(§ "Status is not a message") is a property of the collector rather than of
anything that draws.

**An operation's collector** is made when the operation starts and handed to the
entry when it finishes. There is nothing to attribute: the collector *is* that
entry's detail. This is the whole of the attribution story for an operation's
own work, and it is why the parameter is worth its virality.

**The frame's collector** lives on `App` and holds `uploads`, `scene render`,
`egui pass` and `present`, which no operation runs but which are the second half
of what an operation costs: a file opens on the GUI thread and reaches the
screen an upload later, and both halves are inside the wait `took` measures.

They go to **one** entry, the newest the frame stamps. That is the action whose
effect the frame was uploading, because the uploads reflect the state as of the
last thing recorded before they began. The earlier entries a frame settles did
not cause its work, they waited through it, and copying the table onto them as
well would make a log of a startup read as though the file had been opened three
times, once per row that happened to be pending. Those rows keep an honest
`took`, which is the wait they really had. A frame that stamps nothing has
nobody to charge and discards its events.

On the entry they reach they sit **under one `overhead: uploading and drawing`
row**, last, with a rule above it. Uploading a reconstruction to the GPU is not
part of reading it off the disk: it happens because the document changed, it
happens in the next frame because that is where uploads happen, and it is inside
the wait, which is why one entry carries both. It is still not the operation,
and an entry that does not say so lets a reader take the upload for the load and
draw the wrong conclusion about where a slow action went.

So an expanded entry reads in three parts: what the operation did, then
`elsewhere` closing its account, then a rule, then the overhead. That row costs
what its own stages cost between them, so `elsewhere` is what it was before the
gathering and the entry still reconciles with its headline. How many entries
only waited for this frame is the row's note, `also settled 2 earlier entries`
or `1 earlier entry`, since it is a fact about the frame and belongs beside it.

The rule is painted along the top of the overhead row's own rect rather than
given a row of its own, so the list keeps the uniform row height its
virtualization depends on. The clipboard spells it `---`.

One consequence is worth stating because it looks like a bug otherwise. An entry
written during the egui pass, which is every click, key and menu item, does not
get the tail of its own frame: it is not stamped until the *next* frame, and
that next frame is the one that shows its result. The millisecond or two lands
in `elsewhere`.

**A collector is shared by `&`, with interior mutability**, and that is not an
implementation detail. `TabContext` hands out seven simultaneous `&mut` borrows,
and `AppState::scene_and_log` exists only because two things needed borrowing at
once; a collector reached through `&mut AppState` would conflict with every
panel closure that already holds one. Taking it by `&` also makes the worker
case free: the GUI thread and the worker hold the same `Arc<Collector>`, the
panel reads it each frame under the lock, and no events cross a channel. A
`Mutex<Vec<Detail>>` is ample: a phase costs a lock and a comparison, contention
arises only while a worker runs, and the folding below keeps what is kept small.

### Repeated phases fold

A guard goes where the code already has a boundary, and for a loop body that
means once per trip. A bundle adjustment of three rounds at sixty iterations
opens `linearise`, `normal equations` and the damping ladder five hundred and
forty times between them. Drawn one row each, that is not a breakdown of where
the time went, it is a transcript of the solve, and it would exhaust
`DETAIL_EVENTS` before the first round finished.

So the collector folds them. **Within one enclosing phase, every child phase
sharing a name is one row**, whose time is the sum and which says how many times
it ran:

```
solve                      40.9 s
  round x3                 40.8 s
    linearise x180         12.1 s
    normal equations x180  26.4 s
```

Ordering is by first appearance. A phase that ran once is drawn as it would have
been anyway, with no count, and a message keeps its own place.

**A note is a claim about what a stage did, and one run's words are not true of
a row that folded three of them.** So a folded row keeps both ends, the first
thing any run said and the last where the two differ, and draws them
`first ... last`. A run that says nothing is not a disagreement, so a `reused`
survives the next silent trip through the loop, and runs that came back to what
the first one said leave one note rather than a span that is not there.

Folding happens as the events arrive, so `DETAIL_EVENTS` counts rows kept rather
than phases opened, and a kernel in a long loop cannot push the rest of the
operation out of its own entry.

Two consequences are worth stating. A folded row's time is a sum of wall times,
so for phases that ran on different rayon threads at once it exceeds the span
they actually covered, exactly as a `cpu` figure does; `elsewhere` is clamped at
zero for the reason it always was. And a phase name is now a key rather than a
label, so two unrelated stages under one parent must not share one, which is
what anybody reading the expanded entry would have assumed regardless.

## What carries phases

Overview coverage is a requirement, so this is what must be instrumented rather
than what happens to be. Every row is an operation the log records that has been
seen, or can be expected, to cost more than a frame.

The frame, which every settled entry inherits:

| Phase | Where | Note it carries |
|-------|-------|-----------------|
| `mcp drain` | `App::drain_mcp` | the number of commands, when more than one |
| `uploads` | `App::prepare_uploads` | |
| `points` | `App::prepare_uploads` | the instance count, when it rebuilt |
| `thumbnails` | `App::prepare_uploads` | `reused`, or the image count |
| `patch atlas` | `App::prepare_uploads` | `reused`, or the tile count it packed |
| `deleted mask` | `App::prepare_uploads`, only when it wrote | the number of entries written |
| `track rays` | the CPU-space rebuild | |
| `scene render` | Phase 2 | |
| `egui pass` | Phase 3 | |
| `present` | the queue submit and the present | |

The operations:

| Phase | Where | Seen at |
|-------|-------|---------|
| `open`, with `read`, `derive`, `keypoints`, then `thumbnails` and `patch bitmaps` when the file lacks them, under it; then `append nodes` on the GUI thread | `state::open::open_job` over `SfmrReconstruction::load`, `DisplayThumbnails::build` and `render_display_patch_bitmaps` | 143 ms for the read of a dino open |
| `save`, with `materialise` over `push version`, then `write` | `state::save` | |
| `undo` / `redo` / `go to`, with `history step`, `selection follow` and `forget images` | `state::edits` | 447 ms to 2.36 s across a bulk edit |
| `materialise` | wherever an edit folds an overlay before a kernel call | |
| the kernel a bulk edit runs, by its own name | one row, or the call's own stages where it takes a `Progress` | 838 ms for a resection |
| `find the cluster patches`, then where they are missing `build SIFT features`, `build SIFT index` and `build cluster patches` | the workspace cache, for a run of *Resect Image* ([edits/resect-image.md](edits/resect-image.md)), *Create Track Here* or *Find Nearby Tracks*, the last two of which then find or build the index in `find the SIFT index`; a descriptor search has that phase and the builds of the features and the index alone ([index-files.md](index-files.md#what-reads-them)) | |
| `patch frames`, `read keypoints` and `assemble` | `SfmrReconstruction::to_embedded_patches`, with the frame build's own `read feature scales`, `patch spatial index`, `patch sizes`, `finite patch frames` and `infinity patch frames` nested under the first of them; a count per image under each `.sift` walk | 4.5 s / 1.9 s / 0.92 s on a 4054-image, 1.07M-point capture |
| `patch bitmaps`, with `decode photographs`, `render` and `read regions` | The viewer's convert job reuses `state::open::render_patch_bitmaps` after `to_embedded_patches`; this bitmap column belongs to the new version | |
| `row map` | `RowMap::by_scan` | |
| `push version` | `History::push`, where the budget accounting runs | |
| `localize` and `refine` | the two calls a bench fit makes | |
| `decode images` | `ViewSources` in `state::edits`: the photographs a bench step or *Add image to tracks* reads, through the photograph cache | 0.5 to 1.7 s for a geometry search on a 368-image 4K capture, under 2 ms when repeated |

The five under `uploads` open in `App::prepare_uploads` rather than inside the
`upload` functions they wrap, because the caller is what holds the frame's
collector and what knows which of them ran. Each returns what the phase needs
for its note, which is the skip it had already decided rather than a signal
invented for the row. Three of them are handed their own open phase and report
detail stages under it (below). `deleted mask` is the one that does not always
record: it is called every frame for every node and usually writes nothing, so
its guard is cancelled when it wrote nothing rather than leaving an empty row
under every entry in the log.

A row of that table that expands to nothing but `elsewhere` is a gap in the
coverage rather than a curiosity, and the way to find one is to read the log
after using the viewer normally.

**An open's stages are `SfmrReconstruction::load`'s own**, because they are
where `sfm-explorer` cannot reach: it deliberately does not depend on
`sfmtool-sfmr-format`, so the read and the derived-index build are named by the
core function that does them. The viewer adds the two fill-in stages,
`thumbnails` and `patch bitmaps`, for a file without those columns, and `append
nodes`, which the GUI thread runs at depth 0 when the open's task lands
([background-tasks.md](background-tasks.md) § "Opening a file"). `read` is one
row over `read_sfmr`, which decompresses and
hash-checks inside itself. `keypoints` is the
fill of a `sift_files` file's inline keypoint column from its `.sift` files
(`SfmrReconstruction::fill_keypoints_from_sift`), and records no row for a file
that already carries the column or is `embedded_patches`.

`localize` and `refine` are the two calls a bench fit makes, not stages
inside the kernels: each call registers one patch over a handful of views and
has no overview stage within it, and every other caller runs them once per point
inside a rayon loop, where a phase per call would be the per-item timing
§ "Non-goals" refuses. The call site is the boundary worth naming.

The kernel a bulk edit wraps is one row named after it, except the bundle
adjustment, which takes a `Progress` and reports its own stages underneath. One
row keeps the dominant cost of a resection out of `elsewhere` without inventing
a boundary inside a call that has none to offer; if those kernels later take a
`Progress`, their stages nest under the row that is already there.

`sift cache` is not an operation's. The Image Detail overlay's feature load runs
during the egui pass, so it belongs to the frame's collector and reaches an
entry under `overhead: uploading and drawing`. It records only a real read: a
cache hit is every frame after the first, and a missing `.sift` companion is
retried every frame, so its guard is cancelled in both cases rather than putting
a row in every entry in the log.

What a save stamps is three field assignments and not a stage. The fold's own
row is `materialise`, and `push version` sits under it rather than beside it,
because the version being pushed is the fold's result.

Detail adds, under those: the stages inside each kernel, the steps inside
`uploads`, and the per-pass steps inside `scene render`.

### What detail adds under the uploads

`upload_points`, `upload_thumbnails` and `upload_patches` take a `Progress`,
which is the open phase the frame already made for them, and open
`detail_phase`s under it. Nothing else about them changes: with the checkbox off
the guards are inert, and the overview row is what it was.

| Stage | Under | What it covers |
|-------|-------|----------------|
| `instances` | `points`, `patch atlas` | building the instance rows from the point set |
| `buffers` | `points`, `patch atlas` | the vertex, liveness and uniform buffer writes |
| `point spacing` | `points` | the KD-tree and the nearest-neighbour queries the splat size is taken from |
| `camera spacing` | `points` | the same over the camera centres |
| `bounds` | `points` | the bounding sphere |
| `pick bases` | `points` | re-cutting the global pick index space |
| `pipelines` | wherever it lands | compiling every shader, once per session |
| `atlas` | `thumbnails`, `patch atlas` | allocating the atlas texture |
| `tiles` | `thumbnails`, `patch atlas` | filling the atlas and uploading it, one row of cells per call |
| `scan` | `patch atlas` | finding the points that carry a patch |
| `heights` | `patch atlas` | filling and uploading the height atlas the measured patch surfaces are marched through, one row of cells per call |
| `repack` | `patch atlas` | deciding whether the atlas survives, and rewriting the instances when it does |

Two of those are there because of what they revealed, and both are the reason
the level is worth having at all.

**`pipelines` is not the cost of the upload it appears under.** The render
pipelines are built on first use, by whichever call reaches `ensure_pipelines`
first, and that is usually an upload. Compiling every shader in the viewer is a
one-off of the order of a tenth of a second, and under a row named `points` it
reads as the point cloud being slow to upload. It is a stage of its own,
wherever it lands, and it says `compiled once per session` beside the time.

**`tiles` is what the atlas costs, and the call was the cost rather than the
bytes.** A thumbnail is 64 KiB and a patch tile 2 KiB, and one
`Queue::write_texture` for either used to cost about the same, so an atlas was
priced by how many tiles it held and not by how large they were. That is a fact
about the upload no total can show, and it was visible only because the tiles
are timed apart from the instances built over the same list. It is why both
atlases are now filled a row of cells at a time and uploaded one row per call
(`upload/atlas.rs`), and why the stage's note counts the bands as well as the
tiles.

**A stage that says a count says which count it is**, because a duration with
no quantity beside it cannot be read as fast or slow. `point spacing` carries
the points it walked, `scan` carries how many of them held a patch, `tiles`
carries the tile count and the tile size, and `heights` how many of the
patches are marched.

**The stages under a row should account for the row.** The gap between a
parent's time and its children's is the part nobody named, and on a row that is
mostly gap the breakdown misleads more than the bare total did: it offers an
answer that is not the answer. `pipelines` and `pick bases` exist because the
`points` row had such a gap. This is the detail level's version of the coverage
requirement the overview level carries, and the way to find a breach is to
expand a slow row and add up its children.

## Cancellation

A kernel asks whether it should stop wherever it can stop without leaving a
half-built answer: between iterations, between members, at the top of a batch.
There are two ways to ask, and the `?` one is the default:

```rust
progress.check_cancel()?;              // propagates, nothing to remember
if progress.is_cancelled() { break }   // for a loop handing back what it has
```

**`check_cancel` exists because a polled bool is a thing you can forget.**
`is_cancelled` has to be checked *and* turned into an early return at every
level of the call stack, and a level that forgets makes the whole operation
uncancellable with no compile error and no test failure. frantic reaches for the
same guarantee by throwing `progress_cancel_exception` out of
`check_for_abort()`, which cannot be forgotten because it unwinds; `?` is the
Rust spelling of the same idea, without using unwinding as control flow.

The cost is that `Cancelled` has to reach each kernel's error type, as a
variant or a `From`. That is mechanical, and it buys a property worth having:
cancellation propagates by the same mechanism as every other failure, so a
kernel that already returns `Result` gets it for nothing.

Rayon has no cancellation of its own, so a parallel loop that wants to stop uses
`try_for_each` and short-circuits on the `Err`.

A kernel that never asks is simply not cancellable, and says so by never
touching the flag. A kernel that does not pass a nested call's reports on, as
each item of a parallel loop does not, hands it `progress.silenced()`, which
carries the flag and reports nothing, rather than `Progress::none()`, which
would leave the nested call running after the kernel was cancelled. Under a
detailed `Progress` such a loop may instead hand each item a `tapped` copy
that keeps the item's phase times, and send them after the loop as phases
that have closed, summed over the items by stage: `bench::refine_normals`
does
([refine-normals.md](../core/bench/refine-normals.md#stages-and-progress)).
Their times are sums of wall time over the worker threads, which exceed the
loop's own time as a folded row's do. Which
operations are cancellable, what the button does, and what a cancelled
operation writes to the log are [background-tasks.md](background-tasks.md)'s,
since they are about the worker rather than about the parameter.

## The Action Log's side

```rust
pub(crate) enum Detail {
    Phase { name: String, depth: u8, took: Duration, cpu: Option<Duration>,
            note: Option<String>, note_last: Option<String>, runs: u32 },
    Message { level: Level, depth: u8, text: String },
}

pub(crate) struct Entry {
    // … revision, at, actor, kind, run, failed, took, text …
    /// What the operation reported, in the order it reported it.
    pub detail: Vec<Detail>,
}

impl ActionLog {
    pub(crate) const DETAIL_EVENTS: usize = 128;

    pub(crate) fn is_expanded(&self, revision: u64) -> bool;
    pub(crate) fn toggle_expanded(&mut self, revision: u64);

    /// `took` minus the entry's top-level wall-clock phases, or `None` when it
    /// has no cost yet or no phases.
    pub(crate) fn elsewhere(entry: &Entry) -> Option<Duration>;

    /// Record an entry for work that has already happened: `started` is when
    /// that work began, `detail` what it reported.
    ///
    /// The one call a long operation uses. `started` is what makes a
    /// two-minute solve report two minutes rather than the six milliseconds of
    /// the frame that installed it; the entry still settles on the frame that
    /// draws the result, like every other.
    pub(crate) fn record_done(&mut self, kind: Kind, started: Instant,
                              text: impl Into<String>, detail: Vec<Detail>);
}
```

**The expansion set lives on the log** rather than in egui's memory, because it
is the one piece of panel state a headless test needs to drive and the panel
already takes `&mut ActionLog`. It is keyed on the revision, so an expansion
survives entries dropping at `CAPACITY` and means nothing once its entry is
gone. `clear` empties it along with the buffer.

**The panel's rows.** `ScrollArea::show_rows` needs a row count and a row
mapping, and expansion changes both. The panel builds a small table once per
frame, one entry per expanded revision still held, giving where it expands and
how many rows it adds; a row lookup binary-searches that table and falls through
to the entry at the remaining offset. Expansions are a handful at most, so this
is cheaper than the layout it avoids, and the row height stays uniform.

A fold takes the new value's detail along with its text and its time, because a
folded row is the newest value of the run.

## On the wire

`get_action_log` gains one argument:

| Argument | Type | Default | Meaning |
|----------|------|---------|---------|
| `detail` | boolean | `false` | Include each row's phases and messages |

With it set, a row carries `detail`, an array of `{ "kind": "phase", "name",
"depth", "ms" }` with `"cpu_ms"`, `"note"` and `"runs"` when they apply, and
`{ "kind": "message", "level", "depth", "text" }`, in the order the panel draws
them, plus `"elsewhere_ms"` beside `took_ms`. Off by default, because the detail
is several times the size of the row it hangs off and an agent reading the log
to find out what happened does not want it. An agent that has found a slow row
asks again with `detail` set and `since_revision` just below it.

Three details of that, each of which an implementation has to get right and none
of which the sentence above says. `"note"` is what a reader sees, so a folded
row whose runs disagreed carries the joined `first ... last` rather than one end
of it. `elsewhere` is a field and not a row, so it is absent from the array even
though the panel draws it, and absent altogether on an entry with no cost yet.
And `detail` is present whenever the call asked for it, empty where the entry
recorded nothing, so a reader has no absence to special-case.

That argument asks for what was *recorded*. The level, which decides what gets
recorded, has its own pair, in the shape of the existing display pair:
**`get_timing_detail`** reports it and **`set_timing_detail { enabled }`** sets
it, recording the same `Display` entry the checkbox does, so a human at the
window can see that an agent raised the level. Both answer
`{ "timing_detail": { "enabled": false } }`, the shape the display pair's
document already uses. An agent investigating a slow
operation turns detail on, runs the operation, reads the log with `detail`, and
turns it off, with no restart and no environment variable. That is the case the
pair exists for.

## Testing

`sfmtool-core`, in `progress/tests.rs`:

- `Progress::none()` formats no message, builds no note, and reports no phase;
  a kernel called with it produces byte-identical output to one called before
  this existed.
- A sink receives `Enter` and `Leave` in order, nested phases at the right
  depths, and a message at the depth of the phase it was emitted in.
- **Depth comes from the value, not from the sink.** Two threads each opening a
  phase inside one of their own, reporting into one collector concurrently,
  produce depths that are right for every event; a sink counting `Enter` and
  `Leave` would not. This is the parallel case, and it is the reason the depth
  is a field.
- `Phase::note` reaches the `Leave` for that phase and nowhere else, and
  `progress_note!` does not evaluate its arguments for a phase that is not
  recording. A cancelled `Phase` emits no `Leave`.
- A `detail_phase` reports nothing when detail is off and its note closure is
  not run.
- `check_cancel` returns `Err(Cancelled)` exactly when `is_cancelled` is true,
  and a kernel three calls deep propagates it to the top with no level having
  written anything but `?`.
- A `progress_info!` whose argument calls a function does not call it when
  nothing is listening. The test counts the calls, since this is the one
  property a plain method cannot have.
- A status replaces rather than appends: three `progress_status!` calls leave
  one status and no entry detail, while three `progress_info!` calls leave three
  lines.
- **Nesting.** A child from `split` maps its own 0..1 onto its share of the
  parent's range, two children in sequence cover the parent's range without
  overlap, and `split_evenly(n)` gives n equal shares. A child that reports
  outside 0..1 is clamped into its own share and cannot reach its sibling's.
  Three levels of splitting compose, so the deepest call's fraction lands where
  the arithmetic says.
- **Monotonicity**, asserted against a deliberately misbehaving kernel: one that
  reports its fraction descending, and one that reports 1.0 and then 0.3, both
  leave the global fraction non-decreasing.
- `count(done, Some(total))` emits both the words and a mapped fraction;
  `count(done, None)` emits the words and moves nothing.
- `is_cancelled` is observed by a kernel inside a rayon loop, which stops and
  returns what it had. **The point of this test is the parallel case**, since a
  thread-local collector is what this design exists to avoid.
- Two `Progress` values with different levels used concurrently on two threads
  each see their own level.
- `split_weights` carves as `split` does, degenerate weights included; `at`
  puts a `Progress` back where a `position` was read, keeping its own sink,
  flag and detail; an `OpenPhase` enters and leaves as a guard does, is
  abandoned when dropped, and when not recording stands where its opener
  stood.
- `LiveState` drops the count of an abandoned stage once a sibling enters, and
  keeps the greatest fraction.
- A tally is carried by every `Progress` made from the one it was attached to
  (a phase, a detail phase, a split, a silenced copy, a tapped copy, one put
  back with `at`), is found only by its own type, and is absent from a
  `Progress` it was not attached to.
- `report_phase` sends an `Enter` and a `Leave` at the reporting depth with the
  time and the note it was given, and what is reported inside one depth
  deeper; with no sink it sends nothing and does not call `inside`.

`crates/sfm-explorer/src/scene_renderer/upload/tests.rs`, against the headless
`noop` device:

- Each of the three uploads names its stages, in order, with detail on, and
  names nothing at all with detail off.
- An upload that kept what the GPU held reports the stage that decided that and
  no other: a reused patch atlas is `repack` alone, and a reused thumbnail atlas
  is silence, so the absence of `tiles` is what says the expensive half did not
  run.
- The stages that carry a count carry the upload's own count, not one invented
  for the row.

`crates/sfm-explorer/src/action_log/tests.rs`, headless:

- An operation's collector becomes exactly that entry's detail, and the next
  entry gets none of it.
- `settle` appends the frame's events to the entry it stamps; two entries
  stamped by one frame carry the same frame events and both say the frame was
  shared; a frame that stamps nothing discards them.
- A fold carries the new value's detail and drops the replaced value's.
- **Folding.** Child phases sharing a name under one parent become one row
  carrying the summed time and the count, ordered by first appearance, while the
  same name under two different parents stays two rows. A phase that ran once
  carries no count. A message between two foldable phases keeps its place.
- **A folded note keeps both ends.** Runs that said different things leave the
  first and the last on the row, drawn `first ... last`; a silent run leaves an
  earlier note standing; runs that came back to the first note leave one.
- Folding happens before the cap: an operation opening one phase six hundred
  times leaves one row, not a truncated entry.
- Past `DETAIL_EVENTS` the entry keeps the first `DETAIL_EVENTS` and reports the
  number dropped.
- `elsewhere` is `took` minus the top-level wall-clock phases, ignores `cpu`,
  is `None` before the entry settles, and is never negative: a sum exceeding
  `took` reports zero, since the phases and the settle read the clock at
  different points and a negative duration would be a panic rather than a
  reading.
- Messages are mirrored to `log` at the matching level under
  `sfm_explorer::progress`.
- After each step of `sfmtool-progress`'s `live_state_readings.json` the
  collector's `count`, `counts`, `fraction` and `status` read what the file
  says (`progress/tests.rs`), as the Python binding's do.

Coverage, which is the overview level's own requirement rather than a mechanism
test: every operation in § "What carries phases" records at least one phase,
asserted by driving it headless and reading the entry back. That is the test
that fails when someone adds a slow operation and forgets to name its stages.

Panel, through `test_support::run_frame_headless` and `painted_texts`:

- An entry with detail paints a `+`; one without paints neither `+` nor `-`.
- Toggling paints one row per event, indented, in order, and the row count grows
  by exactly the event count; toggling again restores the original rows.
- A `Warn` message paints its marker in `error_fg_color`.
- A `cpu` figure paints in its own column and is absent from `elsewhere`.
- **Clear** empties the expansion set; **Copy** carries an expanded entry's
  detail and not a collapsed one's.
- The **Detailed timing** checkbox records one `Display` entry when it changes
  and none when clicked to the value it already has.

MCP, in `mcp/tests.rs`: `get_action_log` omits `detail` by default and carries
it when asked, with the depths and order the panel draws;
`set_timing_detail` changes what the next operation records and
`get_timing_detail` reads it back.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| detail level | off | Whether `detail_phase` records. Viewer state, set by the toolbar checkbox or `set_timing_detail`; not read from the environment |
| `ActionLog::DETAIL_EVENTS` | `128` | Events kept per entry; the rest are dropped and counted |
| detail indent | 2 spaces per level | Panel and clipboard alike |

## Non-goals

- **A logging framework in `sfmtool-core`.** `Progress` is a parameter, not a
  facade: it has no global state, no filtering language and no appenders, and a
  caller that wants those routes its sink into `log` as the viewer does.
- **Converting the `prof` modules' batch summaries.** Their stderr report
  answers a whole-run question and keeps its own `SFMTOOL_PROFILE` gate. A
  kernel can report phases to a `Progress` and to its own counters at once, and
  the two are read for different reasons.
- **A profiler.** This times named stages of one operation. Sampling, per-thread
  timelines and flame graphs are what a profiler is for.
- **Per-subsystem levels.** One switch. Somebody who wants only the patch
  kernels' detail reads the rows they want.
- **Timing or messaging per item**, at either level. A per-item figure is a
  count, and `count` is what it is for.
- **Learning the split weights from previous runs.** The Action Log records what
  every phase cost, so a later run could in principle weight its bar from an
  earlier one. It is not worth what it costs: the weights would have to be keyed
  on something that says two runs are comparable, kept somewhere across
  sessions, and reasoned about when they are stale or absent. Declared constants
  are wrong by a little and understandable by anyone reading the call.
- **Persisting the detail or the level.** Both live as long as the session.

## Decided along the way

Two shapes were considered and are not what this is, and the reasons are worth
keeping because both would look like simplifications from outside.

**One dial rather than two.** `frantic` has a single level running `LOG_NONE` to
`LOG_DEBUG`, where this has two message levels plus a separate switch for
detailed phases. Folding them would remove a concept, and it would turn a
user-facing control into a log level: the checkbox is read by somebody who wants
to know where an operation's time went, not by somebody choosing a verbosity.

**A struct with a `dyn Fn` sink rather than a trait.** A trait would let a
caller avoid the indirect call. The struct keeps one type in every signature,
which is what makes `Progress::none()` a drop-in at several hundred call sites
and what keeps a kernel's signature readable. The indirect call has not shown up
in a profile.
