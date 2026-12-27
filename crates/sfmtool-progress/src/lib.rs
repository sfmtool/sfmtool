// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a long computation tells its caller, and how it is told to stop.
//!
//! A crate of its own, depending on nothing but `std`, because the callers are
//! not all in one place: the algorithm crate, the file-format crates whose
//! writes run for seconds, and the viewer that draws the bar all report through
//! the same parameter, and a format crate cannot depend on the algorithm crate
//! to get at it. `sfmtool-core` re-exports the whole of this as its own
//! `progress` module, so `sfmtool_core::progress::Progress` and
//! `sfmtool_core::progress_info!` name what is here.
//!
//! A kernel here runs for anywhere between a millisecond and several minutes,
//! and for that whole time it has no way to say anything. Five things are
//! missing and they are one problem: which stage it is in and what each stage
//! cost (**phases**), a remark worth keeping (**messages**), what it is doing
//! at this instant (**status**), how far along it is (**counts**), and, in the
//! other direction, stop (**cancellation**).
//!
//! A sixth kind of report sits beside them: a **value**, a number the
//! computation reached and names, for a caller that acts on it rather than
//! prints it, such as the cost each iteration of a solve ends at, which a
//! caller comparing two solves reads as they run. It is not a message because
//! a number written into text would have to be parsed back, and a collector
//! that shows messages would print one line per iteration; a collector that
//! compares nothing ignores values.
//!
//! A caller that reads a nested call's events before they reach its own sink,
//! or holds them back, gives the call a [`Progress::tapped`] copy of its
//! `Progress` and passes on what it chooses with [`Progress::forward`].
//!
//! A seventh is not a report at all until its operation ends: a **tally**,
//! the sums an operation keeps of work it does too often to open a phase for
//! each time, such as the reads of a photograph inside a parallel loop. The
//! operation's caller attaches one with [`Progress::tallying`], the code that
//! does the work finds it with [`Progress::tally`] and adds to it, and the
//! caller reports the sums once, as phases that have already run
//! ([`Progress::report_phase`]). The type of the sums belongs to the code
//! that does the work, so this crate carries a reference to it and knows
//! nothing of what it holds.
//!
//! [`Progress`] is the one parameter carrying all five, the values and the
//! tally. A
//! function that can be slow takes a `&Progress`, passes it down, and reports
//! through it; a caller that wants none of this passes `&Progress::none()`,
//! whose every method is a branch on a null sink. Nothing here decides where
//! output goes: the sink is the caller's closure, so the viewer routes it to a
//! panel, a command-line run to stderr, a test to a `Vec`. That is deliberate,
//! because this crate carries no logging dependency and is not about to grow
//! one.
//!
//! ## Why a parameter rather than an ambient collector
//!
//! The obvious alternative is a thread-local the way `tracing` spans work, with
//! nothing threaded through any signature. It does not survive contact with
//! these kernels, because they are rayon-parallel. Work-stealing means the
//! calling thread runs some of the work and the pool runs the rest, so a
//! thread-local collector would capture a nondeterministic subset of what
//! happened, which is worse than capturing nothing at all. A `Sync` parameter
//! captured by the closure does not have the problem: every worker writes to
//! the same sink, and the sink is the caller's.
//!
//! Two smaller reasons point the same way. A process-global counter cannot say
//! what *one* call cost, and per-call attribution is the only question anybody
//! asks of it; and Rust runs tests across threads, so a global collector is
//! state that works until a test spawns a thread.
//!
//! ## Nesting
//!
//! The two things a `Progress` carries nest differently.
//!
//! A **phase** is about time already spent, so it composes by addition: a
//! child's cost is part of its parent's. [`Progress::phase`] hands back a
//! [`Phase`] guard that derefs to a `Progress` one depth deeper over the same
//! range, so a nested call takes `&p` and reports underneath it without being
//! told anything. The depth is carried in the value and never counted at the
//! sink, which is what keeps it right when two rayon threads interleave: a
//! collector matching `Enter` against `Leave` would be wrong the moment they
//! did.
//!
//! A **fraction** is about work remaining and does not compose by addition. If
//! every nested call reported 0..1 on its own terms the bar would run to full
//! and snap back once per stage, so a caller carves a share of its own range
//! for each child with [`Progress::split`], and the child reports within that
//! share without ever learning it is a child.
//!
//! A phase and a split are independent: a phase narrows the depth and keeps the
//! range, a split narrows the range and keeps the depth, and either may contain
//! the other.
//!
//! ## Two levels
//!
//! Overview is always on: [`Progress::phase`] always records, which costs two
//! clock reads and is cheap enough to be a coverage requirement rather than a
//! budget. Detail is a switch, off by default and set per `Progress` value with
//! [`Progress::detailed`], so two callers in one process can legitimately
//! differ and nothing has to be reset. [`Progress::detail_phase`] is completely
//! inert when it is off, which is what makes it affordable to leave those call
//! sites in place.
//!
//! ## Two guarantees, and only one of them lives here
//!
//! A child's range is a subinterval of its parent's, and
//! [`Progress::set_fraction`] clamps its argument into `0.0..=1.0` before
//! mapping it, so a child cannot move the global fraction outside its own
//! slice however wrong its arithmetic is. That guarantee is this module's.
//!
//! The other one, that the fraction a caller *sees* never runs backwards, is
//! the collector's: whoever owns the sink clamps what it reports to the
//! greatest fraction seen so far in the operation. [`Progress`] does not do
//! it, and there is nothing to look for there. A kernel reporting nonsense can
//! stall a bar; only the collector can stop it running the bar backwards,
//! because only the collector sees the whole operation. [`LiveState`] is that
//! half, for a collector to keep: the viewer's and the Python binding's both
//! do.
//!
//! ## Reporting without paying for it
//!
//! [`Progress::message`] takes [`fmt::Arguments`], which defers the formatting
//! but not the evaluation of what is being formatted: `format_args!("{}",
//! expensive())` still calls `expensive()`. So messages are written through the
//! [`crate::progress_info!`], [`crate::progress_warn!`],
//! [`crate::progress_status!`] and [`crate::progress_note!`] macros, which
//! wrap the whole thing in a test of whether anybody is listening. The methods
//! stay public for a caller that has already asked.

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

mod live_state;
pub use live_state::{Count, LiveState, StageCount};

mod phase_log;
pub use phase_log::{LoggedPhase, PhaseLog};

#[cfg(test)]
mod tests;

/// How much a message wants to be noticed.
///
/// There is no per-level filtering yet: [`Progress::wants`] answers the same
/// for both. The level is carried so that a collector can display or mirror it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Worth reading.
    Info,
    /// Worth reading, and something was not as it should be.
    Warn,
}

/// The caller asked the operation to stop.
///
/// Each kernel error type carries this, as a variant or a `From`, so that
/// `progress.check_cancel()?` propagates a cancellation by the same mechanism
/// as every other failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the operation was cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// One thing a computation said, as the sink sees it.
///
/// The borrowed text and names (a phase's name, a count's unit, a value's
/// name) are valid only for the duration of the sink call: a collector that
/// keeps an event, or any of its text, owns what it keeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event<'a> {
    /// A phase opened. What a live panel needs to mark the stage that is
    /// running, before it is over.
    Enter {
        /// The name the phase was opened with.
        phase: &'a str,
        /// How deep it sits, counted from 0 at the operation's top.
        depth: u8,
    },
    /// A phase closed, with what it cost.
    Leave {
        /// The name the matching [`Event::Enter`] carried.
        phase: &'a str,
        /// The same depth the matching [`Event::Enter`] carried.
        depth: u8,
        /// Wall time between the guard being made and being dropped.
        took: Duration,
        /// What [`Phase::note`] said this phase did, if anything.
        note: Option<&'a str>,
    },
    /// Something worth reading, in words. Appends.
    Message {
        /// How much it wants to be noticed.
        level: Level,
        /// The depth of the phase it was emitted inside.
        depth: u8,
        /// The formatted text.
        text: &'a str,
    },
    /// What the operation is doing right now. Replaces whatever it last said,
    /// rather than appending.
    Status {
        /// The formatted text.
        text: &'a str,
    },
    /// How far along, in the reporting call's own unit, for a panel to print
    /// in words: `(7, Some(20), "iteration")`.
    Count {
        /// How many are behind it.
        done: u64,
        /// How many there are in total, when the caller knows.
        total: Option<u64>,
        /// What is being counted, singular: `"image"`, `"iteration"`.
        unit: &'a str,
    },
    /// Where the bar sits, already mapped out of the reporting call's range
    /// into the whole operation's.
    Fraction {
        /// A fraction of the whole operation, in `0.0..=1.0`.
        of_whole: f32,
    },
    /// A number the computation reached, for a caller that acts on it: the
    /// kernel that reports one documents its names, its units and when it is
    /// reported. A collector that compares nothing ignores it.
    Value {
        /// What the number is, as the reporting kernel names it: `"cost"`.
        name: &'a str,
        /// The number.
        value: f64,
    },
}

/// What a long computation tells its caller, and how it is told to stop.
///
/// `Copy`, and small: a shared reference to the sink, a shared reference to the
/// cancel flag, a shared reference to the tally, the detail bit, the phase
/// depth, and the `(offset, extent)` of the range this call owns. A child from [`Progress::split`] or
/// [`Progress::phase`] borrows nothing from the `Progress` it came from, which
/// is what keeps the lifetimes trivial and lets a child outlive the expression
/// that made it.
///
/// It is `Sync` so that a rayon closure can capture it, and it is taken by `&`
/// rather than `&mut` so that it never conflicts with another borrow.
///
/// ```
/// use sfmtool_progress::{Event, Progress};
/// use std::sync::Mutex;
///
/// let seen = Mutex::new(Vec::new());
/// let sink = |event: Event<'_>| {
///     if let Event::Leave { phase, .. } = event {
///         seen.lock().unwrap().push(phase.to_string());
///     }
/// };
/// let progress = Progress::to(&sink);
///
/// {
///     let outer = progress.phase("solve");
///     let _inner = outer.phase("linearise");
/// }
/// assert_eq!(*seen.lock().unwrap(), ["linearise", "solve"]);
/// ```
#[derive(Clone, Copy)]
pub struct Progress<'a> {
    sink: Option<&'a (dyn Fn(Event<'_>) + Sync)>,
    cancel: Option<&'a AtomicBool>,
    /// The sums the operation keeps of its most frequent work, when its
    /// caller attached any ([`Progress::tallying`]).
    tally: Option<&'a (dyn Any + Sync)>,
    detail: bool,
    depth: u8,
    /// Where this call's range starts within the whole operation's `0..=1`.
    offset: f32,
    /// How much of that range this call owns.
    extent: f32,
}

impl Progress<'static> {
    /// Reports nothing, cancels never, detail off.
    ///
    /// What every call site that does not care passes. Every method on it is a
    /// branch on a null sink: nothing is formatted, nothing is allocated, and
    /// the clock is never read.
    pub const fn none() -> Self {
        Progress {
            sink: None,
            cancel: None,
            tally: None,
            detail: false,
            depth: 0,
            offset: 0.0,
            extent: 1.0,
        }
    }
}

impl<'a> Progress<'a> {
    /// Report everything to `sink`, which owns whatever it keeps.
    ///
    /// The sink is called from whichever thread reported, including rayon
    /// workers, which is why it is `Sync` rather than `FnMut`.
    pub fn to(sink: &'a (dyn Fn(Event<'_>) + Sync)) -> Self {
        Progress {
            sink: Some(sink),
            ..Progress::none()
        }
    }

    /// Stop when `flag` is set.
    pub fn cancelled_by(self, flag: &'a AtomicBool) -> Self {
        Progress {
            cancel: Some(flag),
            ..self
        }
    }

    /// The same cancel flag and tally and nothing else: a `Progress` that
    /// reports nothing, with detail off, and is cancelled when this one is.
    /// The tally stays because it is the operation's own sums rather than a
    /// report: work done under a silenced `Progress` is still the
    /// operation's work.
    ///
    /// For a kernel that hands a nested call its cancellation but not its
    /// reports, such as each item of a parallel loop, whose phases would
    /// overwrite one another in the one display, or a nested call whose
    /// phases the kernel's own phases already cover.
    ///
    /// ```
    /// use sfmtool_progress::{Event, Progress};
    /// use std::sync::atomic::{AtomicBool, Ordering};
    /// use std::sync::Mutex;
    ///
    /// let seen = Mutex::new(0);
    /// let sink = |_: Event<'_>| *seen.lock().unwrap() += 1;
    /// let flag = AtomicBool::new(false);
    /// let progress = Progress::to(&sink).cancelled_by(&flag);
    /// let silenced = progress.silenced();
    /// silenced.count(1, Some(2), "items");
    /// let _phase = silenced.phase("nested");
    /// assert_eq!(*seen.lock().unwrap(), 0);
    /// flag.store(true, Ordering::Relaxed);
    /// assert!(silenced.is_cancelled());
    /// ```
    pub fn silenced(&self) -> Progress<'a> {
        Progress {
            cancel: self.cancel,
            tally: self.tally,
            ..Progress::none()
        }
    }

    /// The same `Progress` carrying `tally`, the sums its operation keeps of
    /// work done too often to open a phase for each time.
    ///
    /// Every `Progress` made from this one carries it: a phase, a split, a
    /// [`Self::tapped`] copy and a [`Self::silenced`] one. The code that does
    /// the work asks for it by its type with [`Self::tally`] and adds to it;
    /// whoever attached it reads the sums when the operation ends and reports
    /// them, usually with [`Self::report_phase`].
    ///
    /// The cost of the sums is the tally's own, so attach one only where it
    /// will be read: a caller that reports the sums of a detailed run attaches
    /// it when [`Self::is_detailed`], and otherwise the work's test for a
    /// tally is one branch on a null reference, with no clock read, no
    /// allocation and no atomic write.
    ///
    /// ```
    /// use sfmtool_progress::Progress;
    /// use std::sync::atomic::{AtomicU64, Ordering};
    ///
    /// #[derive(Default)]
    /// struct Reads(AtomicU64);
    ///
    /// fn read(progress: &Progress<'_>) {
    ///     if let Some(reads) = progress.tally::<Reads>() {
    ///         reads.0.fetch_add(1, Ordering::Relaxed);
    ///     }
    /// }
    ///
    /// let reads = Reads::default();
    /// let progress = Progress::none().tallying(&reads);
    /// read(&progress);
    /// read(&progress.silenced());
    /// read(&Progress::none());
    /// assert_eq!(reads.0.load(Ordering::Relaxed), 2);
    /// ```
    pub fn tallying(self, tally: &'a (dyn Any + Sync)) -> Self {
        Progress {
            tally: Some(tally),
            ..self
        }
    }

    /// The tally of type `T` this `Progress` carries, or `None` when it
    /// carries none or one of another type.
    pub fn tally<T: Any>(&self) -> Option<&'a T> {
        let tally: &'a dyn Any = self.tally?;
        tally.downcast_ref()
    }

    /// Report a phase that has already run: its [`Event::Enter`], whatever
    /// `inside` reports through the `Progress` one depth deeper it is handed,
    /// and its [`Event::Leave`] with `took` and `note`. Nothing, and `inside`
    /// is not called, when no sink is attached.
    ///
    /// For sums kept while the work ran, such as a tally's, where the time is
    /// not the time between two calls on one thread: the collector shows the
    /// phase as it shows any other, nested where it is reported.
    ///
    /// ```
    /// use sfmtool_progress::{Event, Progress};
    /// use std::sync::Mutex;
    /// use std::time::Duration;
    ///
    /// let seen = Mutex::new(Vec::new());
    /// let sink = |event: Event<'_>| {
    ///     if let Event::Leave { phase, depth, took, note } = event {
    ///         seen.lock().unwrap().push(format!(
    ///             "{phase} {depth} {} ms {}",
    ///             took.as_millis(),
    ///             note.unwrap_or("")
    ///         ));
    ///     }
    /// };
    /// let progress = Progress::to(&sink);
    /// let ms = Duration::from_millis;
    /// progress.report_phase("reads", ms(30), Some(format_args!("{} reads", 7)), |inside| {
    ///     inside.report_phase("decode", ms(20), None, |_| {});
    /// });
    /// assert_eq!(*seen.lock().unwrap(), ["decode 1 20 ms ", "reads 0 30 ms 7 reads"]);
    /// ```
    pub fn report_phase(
        &self,
        name: &str,
        took: Duration,
        note: Option<fmt::Arguments<'_>>,
        inside: impl FnOnce(&Progress<'a>),
    ) {
        if self.sink.is_none() {
            return;
        }
        let depth = self.depth;
        self.emit(Event::Enter { phase: name, depth });
        inside(&Progress {
            depth: depth.saturating_add(1),
            ..*self
        });
        let note = note.map(fmt::format);
        self.emit(Event::Leave {
            phase: name,
            depth,
            took,
            note: note.as_deref(),
        });
    }

    /// The same `Progress`, at the same depth, over the same range, with the
    /// same detail setting, cancel flag and tally, whose events go to `tap` instead
    /// of to this one's sink.
    ///
    /// For a caller that reads what a nested call reports, or holds it back,
    /// before passing it on: `tap` sees every event the nested call emits,
    /// already carrying its depth and its fraction of the whole operation, and
    /// passes on what it chooses with [`Self::forward`] on this `Progress`.
    /// The two solves of a race report through one each, which is how each
    /// solve's costs reach the comparison while its phases still reach the
    /// caller.
    ///
    /// ```
    /// use sfmtool_progress::{Event, Progress};
    /// use std::sync::Mutex;
    ///
    /// let seen = Mutex::new(Vec::new());
    /// let sink = |event: Event<'_>| {
    ///     if let Event::Enter { phase, depth } = event {
    ///         seen.lock().unwrap().push((phase.to_string(), depth));
    ///     }
    /// };
    /// let progress = Progress::to(&sink);
    /// let outer = progress.phase("outer");
    /// let costs = Mutex::new(Vec::new());
    /// let tap = |event: Event<'_>| {
    ///     if let Event::Value { value, .. } = event {
    ///         costs.lock().unwrap().push(value);
    ///     }
    ///     outer.forward(event);
    /// };
    /// let tapped = outer.tapped(&tap);
    /// tapped.value("cost", 2.5);
    /// let _inner = tapped.phase("inner");
    /// assert_eq!(*costs.lock().unwrap(), [2.5]);
    /// assert_eq!(*seen.lock().unwrap(), [("outer".to_string(), 0), ("inner".to_string(), 1)]);
    /// ```
    pub fn tapped<'b>(&self, tap: &'b (dyn Fn(Event<'_>) + Sync)) -> Progress<'b>
    where
        'a: 'b,
    {
        Progress {
            sink: Some(tap),
            cancel: self.cancel,
            tally: self.tally,
            detail: self.detail,
            depth: self.depth,
            offset: self.offset,
            extent: self.extent,
        }
    }

    /// Send `event` to this `Progress`'s sink as it is, depth and fraction
    /// included: what the tap of a [`Self::tapped`] `Progress` calls to pass
    /// on an event it read. Nothing when no sink is attached.
    pub fn forward(&self, event: Event<'_>) {
        self.emit(event);
    }

    /// Record the phases opened with [`Self::detail_phase`], or not.
    pub fn detailed(self, on: bool) -> Self {
        Progress { detail: on, ..self }
    }

    /// Has the caller asked this to stop? One relaxed atomic load, and `false`
    /// when no flag is attached.
    ///
    /// For a loop that wants to stop and hand back what it has. A loop that
    /// wants to give up instead should use [`Self::check_cancel`].
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// The same question in `?` form, which is how most callers should ask it:
    /// `progress.check_cancel()?` propagates without anything to remember.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] when the attached flag is set.
    pub fn check_cancel(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// Whether detailed phases are being recorded, so a caller can skip
    /// building something only a detailed run would read.
    pub fn is_detailed(&self) -> bool {
        self.detail
    }

    /// Whether anything is listening at this level, so a caller can skip work
    /// nobody will read. The [`crate::progress_info!`] family checks this first.
    ///
    /// True whenever a sink is attached. There is no per-level filter: both
    /// levels answer the same, and the level is a property of the message
    /// rather than a threshold.
    pub fn wants(&self, level: Level) -> bool {
        let _ = level;
        self.sink.is_some()
    }

    /// Append a line.
    ///
    /// Prefer [`crate::progress_info!`] and [`crate::progress_warn!`], which do
    /// not evaluate their arguments when nothing is listening. The message
    /// carries the depth of the phase it was emitted inside.
    pub fn message(&self, level: Level, text: fmt::Arguments<'_>) {
        let Some(sink) = self.sink else { return };
        let depth = self.depth;
        match text.as_str() {
            Some(text) => sink(Event::Message { level, depth, text }),
            None => sink(Event::Message {
                level,
                depth,
                text: &fmt::format(text),
            }),
        }
    }

    /// Replace the one-line statement of what this call is doing right now.
    ///
    /// A status is live state, so it is worth setting where a loop would
    /// otherwise emit one message per item: a name that changes, not a line
    /// that accumulates. An empty text takes the last one back, for a stage whose
    /// status says nothing of the stages after it. Prefer
    /// [`crate::progress_status!`].
    pub fn set_status_message(&self, text: fmt::Arguments<'_>) {
        let Some(sink) = self.sink else { return };
        match text.as_str() {
            Some(text) => sink(Event::Status { text }),
            None => sink(Event::Status {
                text: &fmt::format(text),
            }),
        }
    }

    /// How far along, in this call's own unit.
    ///
    /// A known total also moves the bar, within this call's range: the emitted
    /// [`Event::Count`] is followed by the [`Event::Fraction`] that
    /// `done / total` maps to. `count(done, None, unit)` reports the number and
    /// moves nothing, and a `total` of zero moves nothing either.
    ///
    /// This is what a loop over many items reports. Splitting a range per item
    /// would be the wrong shape and the wrong cost.
    ///
    /// The counts one call reports go in increasing order, since a collector
    /// shows the newest. A loop whose items finish on several threads takes
    /// each count and reports it under one lock, so that a smaller count
    /// cannot reach the sink after a larger one.
    pub fn count(&self, done: u64, total: Option<u64>, unit: &str) {
        if self.sink.is_none() {
            return;
        }
        self.emit(Event::Count { done, total, unit });
        if let Some(total) = total.filter(|total| *total > 0) {
            self.set_fraction(done as f32 / total as f32);
        }
    }

    /// Where this call has got to within its own range, `0.0..=1.0`.
    ///
    /// The argument is clamped into `0.0..=1.0` before it is mapped (and a NaN
    /// is read as `0.0`), so a call cannot report its way out of the range it
    /// was given and into a sibling's.
    pub fn set_fraction(&self, f: f32) {
        if self.sink.is_none() {
            return;
        }
        let f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
        self.emit(Event::Fraction {
            // Nested shares round, so the sum can come out just above 1.
            of_whole: (self.offset + f * self.extent).min(1.0),
        });
    }

    /// Report a number this call reached, under the name its documentation
    /// gives it, for a caller that acts on it as the call runs.
    ///
    /// One branch on a null sink when nothing is listening, so a kernel can
    /// report a number it has already computed once per iteration at no
    /// measurable cost. Report only what is computed anyway: the argument is
    /// evaluated whether or not anything listens.
    pub fn value(&self, name: &str, value: f64) {
        self.emit(Event::Value { name, value });
    }

    /// Carve this call's range into `N` pieces, one per nested call, in
    /// proportion to `weights`.
    ///
    /// The weights are relative: they are normalised to their sum, so
    /// `[1.0, 9.0]` and `[0.1, 0.9]` are the same split. They are constants
    /// chosen by whoever wrote the call, an estimate of how the time divides,
    /// and one that is wrong makes the bar uneven rather than untrue.
    ///
    /// Split for stages, not for items: a handful of distinct steps get a
    /// `split`, and a loop over a hundred thousand of anything reports
    /// [`Self::count`] instead.
    ///
    /// A weight that is negative, zero or not finite counts as zero. If that
    /// leaves nothing positive to normalise by, the range is split evenly,
    /// since a caller that says nothing usable about the division is better
    /// served by an even bar than by a panic or a dead one.
    ///
    /// ```
    /// use sfmtool_progress::Progress;
    ///
    /// let progress = Progress::none();
    /// let [_materialise, solve, _row_map] = progress.split([0.05, 0.90, 0.05]);
    /// // `solve` reports its own 0..1, and it lands in 0.05..0.95.
    /// solve.set_fraction(0.5);
    /// ```
    pub fn split<const N: usize>(&self, weights: [f32; N]) -> [Progress<'a>; N] {
        let mut pieces = [*self; N];
        self.carve(&weights, &mut pieces);
        pieces
    }

    /// [`Self::split`] for a number of pieces known only at run time: one
    /// piece per weight, in order, by the same rules. No weights give no
    /// pieces.
    ///
    /// For a caller whose stages are data rather than code, such as the
    /// Python binding of this type, which is handed a list of weights.
    ///
    /// ```
    /// use sfmtool_progress::Progress;
    ///
    /// let progress = Progress::none();
    /// let pieces = progress.split_weights(&[1.0, 3.0]);
    /// assert_eq!(pieces.len(), 2);
    /// ```
    pub fn split_weights(&self, weights: &[f32]) -> Vec<Progress<'a>> {
        let mut pieces = vec![*self; weights.len()];
        self.carve(weights, &mut pieces);
        pieces
    }

    /// Set each of `pieces` to its share of this call's range, in proportion
    /// to the weight beside it. The one place the weights are normalised, for
    /// [`Self::split`] and [`Self::split_weights`].
    fn carve(&self, weights: &[f32], pieces: &mut [Progress<'a>]) {
        let usable = |weight: f32| {
            if weight.is_finite() && weight > 0.0 {
                weight
            } else {
                0.0
            }
        };
        // Every share is finite and non-negative, so the sum is either usable
        // or one of two degenerate cases: nothing positive was given, or the
        // weights were large enough to overflow. Either splits evenly.
        let total: f32 = weights.iter().map(|weight| usable(*weight)).sum();
        let even = total <= 0.0 || !total.is_finite();
        let share = |weight: f32| if even { 1.0 } else { usable(weight) };
        let total = if even { weights.len() as f32 } else { total };
        let mut start = 0.0f32;
        for (piece, weight) in pieces.iter_mut().zip(weights) {
            let part = share(*weight);
            *piece = Progress {
                offset: self.offset + self.extent * (start / total),
                extent: self.extent * (part / total),
                ..*self
            };
            start += part;
        }
    }

    /// `n` equal pieces, for a loop with a known trip count whose body is big
    /// enough to report progress of its own.
    pub fn split_evenly(&self, n: usize) -> impl Iterator<Item = Progress<'a>> {
        let parent = *self;
        let n_f = n as f32;
        (0..n).map(move |i| Progress {
            offset: parent.offset + parent.extent * (i as f32 / n_f),
            extent: parent.extent / n_f,
            ..parent
        })
    }

    /// Open a phase, which closes when the guard drops.
    ///
    /// Always recorded, when there is a sink to record it to. This is the
    /// overview level, and it is a coverage requirement rather than a budget:
    /// every stage of an operation that can exceed a frame should have one, so
    /// that the first question about a surprising number is never
    /// unanswerable.
    ///
    /// The name lives as long as this `Progress`'s sink, since the guard
    /// holds it until it drops and sends it again in [`Event::Leave`].
    pub fn phase(&self, name: &'a str) -> Phase<'a> {
        self.guard(name, self.enter(name))
    }

    /// The same, recorded only when [`Self::is_detailed`], and inert
    /// otherwise: no clock read, no allocation, no event, and the guard's inner
    /// `Progress` stays at this depth, because no phase was opened.
    pub fn detail_phase(&self, name: &'a str) -> Phase<'a> {
        self.guard(name, self.enter_detail(name))
    }

    fn guard(&self, name: &'a str, open: OpenPhase) -> Phase<'a> {
        Phase {
            inner: self.at(open.position()),
            name,
            open,
        }
    }

    /// Open a phase as [`Self::phase`] does, emitting its [`Event::Enter`],
    /// and hand back what closing it needs as a value that borrows nothing.
    ///
    /// For a caller that cannot hold a [`Phase`] guard, because the phase
    /// closes in another call than the one that opened it: the Python
    /// binding's `Phase` holds one between its `__enter__` and its
    /// `__exit__`. Close it with [`OpenPhase::leave`]; dropping it instead
    /// abandons the phase, as [`Phase::cancel`] does. Nested calls report
    /// through `self.at(open.position())`.
    ///
    /// ```
    /// use sfmtool_progress::{Event, Progress};
    /// use std::sync::Mutex;
    ///
    /// let seen = Mutex::new(Vec::new());
    /// let sink = |event: Event<'_>| match event {
    ///     Event::Enter { phase, depth } | Event::Leave { phase, depth, .. } => {
    ///         seen.lock().unwrap().push((phase.to_string(), depth));
    ///     }
    ///     _ => {}
    /// };
    /// let progress = Progress::to(&sink);
    /// let open = progress.enter("solve");
    /// progress.at(open.position()).phase("round");
    /// open.leave(&progress, "solve");
    /// assert_eq!(
    ///     *seen.lock().unwrap(),
    ///     [("solve".into(), 0), ("round".into(), 1), ("round".into(), 1), ("solve".into(), 0)]
    /// );
    /// ```
    pub fn enter(&self, name: &str) -> OpenPhase {
        self.open(name, true)
    }

    /// [`Self::enter`] as [`Self::detail_phase`] opens: recorded only when
    /// [`Self::is_detailed`], and inert otherwise.
    pub fn enter_detail(&self, name: &str) -> OpenPhase {
        self.open(name, self.detail)
    }

    fn open(&self, name: &str, enabled: bool) -> OpenPhase {
        let recording = enabled && self.sink.is_some();
        if recording {
            self.emit(Event::Enter {
                phase: name,
                depth: self.depth,
            });
        }
        OpenPhase {
            at: self.position(),
            started: recording.then(Instant::now),
            note: None,
            recording,
        }
    }

    /// Where this `Progress` stands in its operation: its depth and the range
    /// it owns. Not its sink, its cancel flag or its detail setting.
    ///
    /// For a caller that keeps a child's place in a value that borrows
    /// nothing, and rebuilds the child with [`Self::at`] when it reports.
    pub fn position(&self) -> Position {
        Position {
            depth: self.depth,
            offset: self.offset,
            extent: self.extent,
        }
    }

    /// The same `Progress`, sink, cancel flag and detail setting, standing at
    /// `position`.
    ///
    /// A [`Position`] comes only from [`Self::position`] or
    /// [`OpenPhase::position`], so this cannot give a call a range that no
    /// `Progress` of the operation was given.
    ///
    /// ```
    /// use sfmtool_progress::Progress;
    ///
    /// let progress = Progress::none();
    /// let [_, second] = progress.split([1.0, 1.0]);
    /// let place = second.position();
    /// assert_eq!(progress.at(place).position(), place);
    /// ```
    pub fn at(self, position: Position) -> Self {
        Progress {
            depth: position.depth,
            offset: position.offset,
            extent: position.extent,
            ..self
        }
    }

    #[inline]
    fn emit(&self, event: Event<'_>) {
        if let Some(sink) = self.sink {
            sink(event);
        }
    }
}

impl fmt::Debug for Progress<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Progress")
            .field("reporting", &self.sink.is_some())
            .field("cancellable", &self.cancel.is_some())
            .field("tallying", &self.tally.is_some())
            .field("detail", &self.detail)
            .field("depth", &self.depth)
            .field("offset", &self.offset)
            .field("extent", &self.extent)
            .finish()
    }
}

/// An open phase, and the `Progress` for whatever runs inside it.
///
/// Derefs to a [`Progress`] one depth deeper, over the same range and the same
/// sink, so a nested call is `inner(&phase)?` and its phases nest under this
/// one without anything being passed but the guard.
///
/// Dropping the guard emits [`Event::Leave`] with the depth its
/// [`Event::Enter`] used, the wall time it stood for, and whatever
/// [`Phase::note`] was told.
pub struct Phase<'a> {
    inner: Progress<'a>,
    name: &'a str,
    open: OpenPhase,
}

impl Phase<'_> {
    /// Say what this phase did, for the column beside its time: `reused`,
    /// `46 231 points`.
    ///
    /// Replaces whatever the phase was last told. Prefer [`crate::progress_note!`],
    /// which does not evaluate its arguments for a phase that is not
    /// recording.
    pub fn note(&mut self, note: fmt::Arguments<'_>) {
        self.open.note(note);
    }

    /// Whether this guard will record anything at all.
    ///
    /// False for a [`Progress::detail_phase`] on a `Progress` whose detail is
    /// off, and false for any phase on a `Progress` with no sink.
    pub fn is_recording(&self) -> bool {
        self.open.is_recording()
    }

    /// Drop the guard without recording: the phase did not run.
    ///
    /// The opening [`Event::Enter`] has already been sent, so a collector
    /// tracking what is open should treat a phase that never closes as one that
    /// was abandoned.
    pub fn cancel(mut self) {
        self.open.recording = false;
    }
}

/// Where a `Progress` stands in its operation: its depth and the range of the
/// whole it owns, as [`Progress::position`] reads it and [`Progress::at`]
/// puts a `Progress` back.
///
/// Opaque, so that a position can only come from a `Progress` that stood
/// there or from the phase it opened ([`OpenPhase::position`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    depth: u8,
    /// Where the range starts within the whole operation's `0..=1`.
    offset: f32,
    /// How much of that range is owned.
    extent: f32,
}

/// A phase that [`Progress::enter`] opened and that has not closed, holding
/// what its [`Event::Leave`] needs and borrowing nothing.
///
/// What a [`Phase`] guard holds, for a caller that cannot hold the guard
/// itself because the phase closes in another call than the one that opened
/// it. [`Self::leave`] closes it; dropping it without that abandons it, as
/// [`Phase::cancel`] does: no [`Event::Leave`] is sent.
#[derive(Debug)]
pub struct OpenPhase {
    /// The position of the `Progress` that opened it, whose depth the
    /// opening [`Event::Enter`] carried. Kept rather than recomputed from the
    /// inner depth so that a saturated depth still closes what it opened.
    at: Position,
    started: Option<Instant>,
    note: Option<String>,
    recording: bool,
}

impl OpenPhase {
    /// Where whatever runs inside the phase reports: one depth deeper over
    /// the same range, or the opening `Progress`'s own position when the
    /// phase is not recording, since no phase was opened.
    pub fn position(&self) -> Position {
        if self.recording {
            Position {
                depth: self.at.depth.saturating_add(1),
                ..self.at
            }
        } else {
            self.at
        }
    }

    /// Say what this phase did, as [`Phase::note`] does.
    pub fn note(&mut self, note: fmt::Arguments<'_>) {
        if !self.recording {
            return;
        }
        self.note = Some(fmt::format(note));
    }

    /// Whether it will record anything at all, as [`Phase::is_recording`]
    /// says.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Close the phase, sending its [`Event::Leave`] with `name`, the depth it
    /// opened at, the time since it opened and its note, to the sink of
    /// `progress`, which is the `Progress` that opened it or one reporting to
    /// the same sink. Nothing when it is not recording.
    pub fn leave(mut self, progress: &Progress<'_>, name: &str) {
        self.close(progress, name);
    }

    /// What [`Self::leave`] and a [`Phase`] guard's `Drop` do: send the
    /// [`Event::Leave`] once, and record nothing after it.
    fn close(&mut self, progress: &Progress<'_>, name: &str) {
        if !std::mem::replace(&mut self.recording, false) {
            return;
        }
        let took = self
            .started
            .map_or(Duration::ZERO, |started| started.elapsed());
        progress.emit(Event::Leave {
            phase: name,
            depth: self.at.depth,
            took,
            note: self.note.as_deref(),
        });
    }
}

impl<'a> std::ops::Deref for Phase<'a> {
    type Target = Progress<'a>;

    fn deref(&self) -> &Progress<'a> {
        &self.inner
    }
}

impl Drop for Phase<'_> {
    fn drop(&mut self) {
        self.open.close(&self.inner, self.name);
    }
}

impl fmt::Debug for Phase<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Phase")
            .field("name", &self.name)
            .field("depth", &self.open.at.depth)
            .field("recording", &self.open.recording)
            .field("note", &self.open.note)
            .finish()
    }
}

/// Append a [`Level::Info`] message to a [`Progress`], evaluating nothing when
/// nothing is listening.
///
/// The first argument is anything that derefs to a `Progress`, which includes a
/// [`Phase`] guard; the rest is a `format!` call.
///
/// ```
/// use sfmtool_progress::{Event, Progress};
/// use sfmtool_progress::progress_info;
/// use std::sync::Mutex;
///
/// fn expensive() -> usize {
///     unreachable!("nobody is listening, so this is never called")
/// }
///
/// let quiet = Progress::none();
/// progress_info!(quiet, "{} points", expensive());
///
/// let seen = Mutex::new(Vec::new());
/// let sink = |event: Event<'_>| {
///     if let Event::Message { text, .. } = event {
///         seen.lock().unwrap().push(text.to_string());
///     }
/// };
/// progress_info!(Progress::to(&sink), "{} points", 17);
/// assert_eq!(*seen.lock().unwrap(), ["17 points"]);
/// ```
#[macro_export]
macro_rules! progress_info {
    ($progress:expr, $($arg:tt)*) => {{
        let progress = &$progress;
        if progress.wants($crate::Level::Info) {
            progress.message(
                $crate::Level::Info,
                ::core::format_args!($($arg)*),
            );
        }
    }};
}

/// Append a [`Level::Warn`] message to a [`Progress`], evaluating nothing when
/// nothing is listening.
///
/// ```
/// use sfmtool_progress::{Event, Level, Progress};
/// use sfmtool_progress::progress_warn;
/// use std::sync::Mutex;
///
/// let seen = Mutex::new(Vec::new());
/// let sink = |event: Event<'_>| {
///     if let Event::Message { level, text, .. } = event {
///         seen.lock().unwrap().push((level, text.to_string()));
///     }
/// };
/// let progress = Progress::to(&sink);
/// progress_warn!(progress, "{} views below the ZNCC floor", 3);
///
/// let seen = seen.lock().unwrap();
/// assert_eq!(seen[0].0, Level::Warn);
/// assert_eq!(seen[0].1, "3 views below the ZNCC floor");
/// ```
#[macro_export]
macro_rules! progress_warn {
    ($progress:expr, $($arg:tt)*) => {{
        let progress = &$progress;
        if progress.wants($crate::Level::Warn) {
            progress.message(
                $crate::Level::Warn,
                ::core::format_args!($($arg)*),
            );
        }
    }};
}

/// Replace what a [`Progress`] is saying it is doing right now, evaluating
/// nothing when nothing is listening.
///
/// This is what a loop over many named things reports: one line that changes,
/// rather than one line per item that accumulates.
///
/// ```
/// use sfmtool_progress::{Event, Progress};
/// use sfmtool_progress::progress_status;
/// use std::sync::Mutex;
///
/// let latest = Mutex::new(String::new());
/// let sink = |event: Event<'_>| {
///     if let Event::Status { text } = event {
///         *latest.lock().unwrap() = text.to_string();
///     }
/// };
/// let progress = Progress::to(&sink);
/// for name in ["dino_42.jpg", "dino_43.jpg"] {
///     progress_status!(progress, "{name}");
/// }
/// assert_eq!(*latest.lock().unwrap(), "dino_43.jpg");
/// ```
#[macro_export]
macro_rules! progress_status {
    ($progress:expr, $($arg:tt)*) => {{
        let progress = &$progress;
        if progress.wants($crate::Level::Info) {
            progress.set_status_message(::core::format_args!($($arg)*));
        }
    }};
}

/// Say what an open [`Phase`] did, evaluating nothing when that phase is not
/// recording.
///
/// The first argument is a mutable [`Phase`] binding, since the note is carried
/// to the phase's own [`Event::Leave`].
///
/// ```
/// use sfmtool_progress::{Event, Progress};
/// use sfmtool_progress::progress_note;
/// use std::sync::Mutex;
///
/// let seen = Mutex::new(Vec::new());
/// let sink = |event: Event<'_>| {
///     if let Event::Leave { phase, note, .. } = event {
///         seen.lock().unwrap().push((phase.to_string(), note.map(str::to_string)));
///     }
/// };
/// let progress = Progress::to(&sink);
/// {
///     let mut packing = progress.phase("patch atlas");
///     progress_note!(packing, "{} tiles", 46_231);
/// }
/// assert_eq!(
///     *seen.lock().unwrap(),
///     [("patch atlas".to_string(), Some("46231 tiles".to_string()))]
/// );
/// ```
#[macro_export]
macro_rules! progress_note {
    ($phase:expr, $($arg:tt)*) => {{
        let phase = &mut $phase;
        if phase.is_recording() {
            phase.note(::core::format_args!($($arg)*));
        }
    }};
}
