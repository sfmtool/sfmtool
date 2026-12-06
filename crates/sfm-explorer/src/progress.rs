// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a long operation's progress lands in the viewer.
//!
//! `sfmtool_core` hands a slow function a [`Progress`], which is a sink and
//! nothing else: the caller decides where the events go. This is the viewer's
//! sink. A [`Collector`] is made when an operation starts, reported into while
//! it runs, and emptied into the Action Log entry the operation writes, so
//! there is nothing to attribute afterwards: the collector *is* that entry's
//! detail.
//!
//! See `specs/gui/operation-progress.md`.
//!
//! ## Shared by `&`, never by `&mut`
//!
//! Every method here takes `&self`, and the events land behind a `Mutex`. That
//! is not a style preference. `TabContext` hands out seven simultaneous `&mut`
//! borrows and `AppState::scene_and_log` exists only because two things needed
//! borrowing at once, so a collector reached through `&mut AppState` would
//! conflict with every panel closure that already holds one. Taking it by `&`
//! also makes the worker case free: a background thread and the GUI thread hold
//! the same collector, and nothing crosses a channel.
//!
//! ## What is kept, and what is only the latest
//!
//! Phases and messages are the entry's detail, in the order they happened.
//! [`Event::Status`], [`Event::Count`] and [`Event::Fraction`] are live state:
//! they say what the operation is doing *now* and how far along it is, so only
//! the newest of each is kept and none of them reaches [`Collector::take`]. A
//! status in particular is never part of an entry, because by the time the
//! entry exists the answer to "what is it doing" is "finished".
//!
//! ## Repeated phases fold, in the entry
//!
//! A guard goes where the code already has a boundary, and for a loop body that
//! means once per trip: a bundle adjustment of three rounds at sixty iterations
//! opens `linearise` and its two siblings five hundred and forty times. Drawn
//! one row each that is a transcript of the solve rather than a breakdown of
//! it, and it would exhaust `ActionLog::DETAIL_EVENTS` before the first round
//! finished. So within one enclosing phase every child sharing a name is one
//! row, whose time is the sum and which carries the count, ordered by first
//! appearance. Folding happens as the events arrive, which is what makes the
//! cap count rows kept rather than phases opened.
//!
//! The unfolded sequence is kept too, and is what [`Collector::live`] returns.
//! A reader watching an operation is watching it happen, so the Background
//! panel draws each round as it arrives with what that round cost and said,
//! while the entry that outlives it is the summary. One collector, two
//! questions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sfmtool_core::progress::{Event, Level, Phase, Progress};

#[cfg(test)]
mod tests;

/// One row of an Action Log entry's breakdown.
///
/// A phase is a stage that ran and what it cost; a message is something the
/// operation said. Both carry the depth they were reported at, which the panel
/// draws as an indent, and both sit in one sequence so that an expanded entry
/// reads as a short transcript rather than as a table beside a list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Detail {
    /// A stage, and what the runs of it under this parent cost between them.
    Phase {
        /// The name the stage was opened with, which after folding is a key as
        /// well as a label: two unrelated stages under one parent must not
        /// share one.
        name: String,
        /// How deep it sits, counted from 0 at the operation's top.
        depth: u8,
        /// Wall time, summed over `runs`.
        took: Duration,
        /// Thread-summed CPU time, when the stage reports one. Never folded
        /// into a wall-clock total: eight seconds of CPU inside one second of
        /// wall is not eight seconds of anybody's wait.
        cpu: Option<Duration>,
        /// What the stage said it did, for the column beside its time, from
        /// the first run that said anything.
        note: Option<String>,
        /// What the last run said, where it differed from the first. A folded
        /// row shows both ends rather than asserting one run's words of all of
        /// them, and rather than saying nothing and losing them both.
        note_last: Option<String>,
        /// How many times the stage ran under this parent. 1 for a stage that
        /// ran once, which is drawn with no count at all.
        runs: u32,
    },
    /// Something the operation said, at the depth of the phase it was said
    /// inside.
    Message {
        /// How much it wants to be noticed.
        level: Level,
        /// The depth of the phase it was emitted inside.
        depth: u8,
        /// The formatted text.
        text: String,
    },
}

/// How far along an operation said it was, in its own unit.
///
/// Live state, like the status and the fraction beside it: only the newest is
/// kept, and it never reaches an Action Log entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Count {
    /// How many are behind it.
    pub(crate) done: u64,
    /// How many there are in total, when the operation knows.
    pub(crate) total: Option<u64>,
    /// What is being counted, singular: `"image"`, `"iteration"`.
    pub(crate) unit: String,
}

/// One stage's newest count, as [`Collector::counts`] lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageCount {
    /// The count as the stage reported it.
    pub(crate) count: Count,
    /// Whether a stage is open inside the one that reported it: a solve
    /// that has counted four rounds done and has its fifth round open is
    /// under way on the fifth. False between rounds, and for the newest count
    /// standing in for a stage that has closed.
    pub(crate) under_way: bool,
}

/// What an operation has reported so far, as a panel draws it mid-flight.
///
/// Two things separate this from what [`Collector::take`] hands an Action Log
/// entry, and both are about watching rather than reading:
///
/// - **A phase that is still open carries the time it has been open**, so a
///   stage forty seconds into a run says forty seconds rather than nothing.
/// - **Nothing is folded.** Each run of a phase is its own row with its own
///   cost and its own note, in the order it happened. The entry folds because
///   the question it answers afterwards is where the time went; a reader
///   watching wants to see each round arrive.
pub(crate) struct Live {
    /// The rows, one per run and one per message, in the order they happened.
    pub(crate) rows: Vec<Detail>,
    /// Which of `rows` are open, outermost first. The last of them is the stage
    /// the operation is actually in, which is what a spinner names.
    pub(crate) open: Vec<usize>,
}

/// Somewhere for one operation's events to land. Shared, never borrowed
/// mutably.
pub(crate) struct Collector {
    /// Everything the sink writes. An `Arc` because the sink closure below
    /// holds the other end of it, which is what lets [`Collector::progress`]
    /// hand out a `Progress` borrowing only `&self`.
    state: Arc<Mutex<State>>,
    /// The closure [`Progress::to`] is handed. Owned here rather than built per
    /// call, so that it can be lent for as long as the collector lives.
    sink: Box<dyn Fn(Event<'_>) + Send + Sync>,
    /// Whether `detail_phase` records, carried on every `Progress` this hands
    /// out.
    ///
    /// A field the collector is built with rather than something read from the
    /// environment: the viewer sets it per operation, so two callers in one
    /// process can legitimately differ. `SFMTOOL_PROFILE` keeps the meaning it
    /// has always had, which is the `prof` modules.
    detail: bool,
}

impl Collector {
    /// A collector for one operation, recording detailed phases or not.
    pub(crate) fn new(detail: bool) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let written = Arc::clone(&state);
        Collector {
            state,
            sink: Box::new(move |event| lock(&written).record(event)),
            detail,
        }
    }

    /// The same, calling `notify` after every event it records.
    ///
    /// What a background operation needs and a synchronous one does not: the
    /// thread reading this collector is not the thread writing it, so it has
    /// to be told there is something new to read. The hook runs outside the
    /// lock, and it is handed nothing -- what was reported is in here, and a
    /// reader asks this rather than being sent a copy.
    pub(crate) fn reporting(detail: bool, notify: Box<dyn Fn() + Send + Sync>) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let written = Arc::clone(&state);
        Collector {
            state,
            sink: Box::new(move |event| {
                lock(&written).record(event);
                notify();
            }),
            detail,
        }
    }

    /// What the operation reports through: a `Progress` at depth 0, over the
    /// whole `0..=1` range, at this collector's detail level.
    pub(crate) fn progress(&self) -> Progress<'_> {
        let sink: &(dyn Fn(Event<'_>) + Sync) = &*self.sink;
        Progress::to(sink).detailed(self.detail)
    }

    /// Time a phase of the viewer's own work, around code that takes no
    /// `Progress` of its own.
    pub(crate) fn phase(&self, name: &'static str) -> Phase<'_> {
        self.progress().phase(name)
    }

    /// Everything reported so far, in order, leaving the collector empty.
    ///
    /// The live state is left alone: it is the newest thing the operation said,
    /// not part of what it did.
    pub(crate) fn take(&self) -> Vec<Detail> {
        lock(&self.state).take()
    }

    /// The same rows, copied rather than taken, for a panel drawing an
    /// operation that is still reporting.
    pub(crate) fn live(&self) -> Live {
        lock(&self.state).live()
    }

    /// What the operation last said it was doing, if anything.
    pub(crate) fn status(&self) -> Option<String> {
        lock(&self.state).status.clone()
    }

    /// The newest count the operation reported, if any: the wire's `progress`.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn count(&self) -> Option<Count> {
        lock(&self.state).count.clone()
    }

    /// The newest count of each stage that reported one and is still open,
    /// outermost first, or the newest count alone where none of those stages
    /// is still open.
    ///
    /// A nested loop counts at each level: a bundle adjustment counts its
    /// rounds in the solve and its iterations in each round, and the newest
    /// count alone is the iteration, which says nothing about which round it
    /// is in. A count belongs to the stage that was innermost when it arrived
    /// and goes when that stage closes, so a finished round's iteration count
    /// does not stay beside the next round's. Each says whether a stage is
    /// open inside the one that reported it, which is how a reader of the
    /// counts tells that work on the next unit has started.
    pub(crate) fn counts(&self) -> Vec<StageCount> {
        lock(&self.state).counts()
    }

    /// How far along the operation is, in `0.0..=1.0` of the whole, if it has
    /// said.
    pub(crate) fn fraction(&self) -> Option<f32> {
        lock(&self.state).fraction
    }
}

/// Take the lock, poisoned or not.
///
/// The state is rows of text and durations, so a panic part-way through one
/// event leaves it stale at worst; losing the rest of an operation's breakdown
/// to a second panic would be the larger failure.
fn lock(state: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One phase that has been entered and not yet left.
///
/// The stream is flat and carries its own depth, and a parent's `Leave` arrives
/// *after* its children's, so the enclosing phase has to be tracked as the
/// events are consumed rather than worked out afterwards. This stack is that.
///
/// The depth is never *counted* here, only compared: an event's own depth is
/// what says where it sits, and a phase still open at or below the depth of the
/// one arriving cannot be enclosing it, so it is dropped. That keeps the stack
/// honest across a `Phase::cancel`, which opens without closing. What it cannot
/// keep honest is two rayon workers opening phases at once, where one stack
/// cannot say which of them a third event is inside; the events carry no thread
/// of their own, so a parallel region's children can fold under the wrong
/// parent. The depths they are drawn at stay right, which is what the spec
/// makes the guarantee about.
struct Open {
    /// The depth the opening [`Event::Enter`] carried.
    depth: u8,
    /// Which row of [`State::rows`] the phase folds into.
    row: usize,
    /// Which row of [`State::transcript`] this run of it is, which is a row of
    /// its own however many times the phase has been entered before.
    line: usize,
    /// When this run of the phase was entered.
    ///
    /// The guard on the other side of the sink keeps one of these too and
    /// reports the difference as `took` when it closes, but a panel drawing a
    /// stage that has not closed cannot wait for that, so the collector times
    /// the open run itself. The two are the same clock read a few instructions
    /// apart.
    since: Instant,
}

/// The row each fold has claimed, where the fold a phase belongs to is the
/// row of the phase enclosing it, and its name.
///
/// The enclosing *row* rather than the enclosing name, because the parent has
/// already been folded by the time a child arrives. Three `round` guards are
/// one row, so the `linearise` inside each of them shares one parent and folds
/// into one row too, while the same name under two genuinely different parents
/// keys differently and stays two rows.
///
/// Held as a map from the enclosing row to a map from name to row, rather
/// than one map keyed by the pair, so that a phase entered again finds its row
/// by the name its event lends without copying the name into a key: a name is
/// copied only when its fold first claims a row.
type Folds = HashMap<Option<usize>, HashMap<String, usize>>;

#[derive(Default)]
struct State {
    /// The rows, in the order they first appeared, folded: this is the entry's
    /// breakdown, and it answers "where did the time go".
    rows: Vec<Detail>,
    /// The same events, unfolded and in the order they happened: one row per
    /// run of a phase and one per message, which is what a panel watching a
    /// live operation draws.
    ///
    /// Kept beside `rows` rather than instead of them because the two answer
    /// different questions. A reader watching an operation wants to see it
    /// happen, round by round, each with what it said; a reader finding the
    /// entry afterwards wants to know where the time went, and a transcript of
    /// five hundred and forty `linearise` rows is no answer to that. Folding
    /// as the events arrive is also what keeps the entry inside
    /// `ActionLog::DETAIL_EVENTS`, so it cannot become a post-pass.
    transcript: Vec<Detail>,
    /// The phases entered and not yet left, innermost last.
    open: Vec<Open>,
    /// Which row each fold has already claimed.
    folds: Folds,
    status: Option<String>,
    count: Option<Count>,
    /// The newest count of each stage that reported one, keyed by the
    /// transcript line of that stage's run, `None` for a count reported
    /// outside every phase. Live state, like `count`.
    staged: Vec<(Option<usize>, Count)>,
    fraction: Option<f32>,
}

impl State {
    fn record(&mut self, event: Event<'_>) {
        match event {
            Event::Enter { phase, depth } => self.enter(phase, depth),
            Event::Leave {
                phase,
                depth,
                took,
                note,
            } => self.leave(phase, depth, took, note),
            Event::Message { level, depth, text } => {
                // Mirrored unconditionally, as Action Log entries already are:
                // a `RUST_LOG` capture of a session is the stream of what
                // happened, and is the piece that makes these messages useful
                // outside the window.
                match level {
                    Level::Info => log::info!(target: "sfm_explorer::progress", "{text}"),
                    Level::Warn => log::warn!(target: "sfm_explorer::progress", "{text}"),
                }
                self.rows.push(Detail::Message {
                    level,
                    depth,
                    text: text.to_string(),
                });
                self.transcript.push(Detail::Message {
                    level,
                    depth,
                    text: text.to_string(),
                });
            }
            Event::Status { text } => self.status = Some(text.to_string()),
            Event::Count { done, total, unit } => {
                let count = Count {
                    done,
                    total,
                    unit: unit.to_string(),
                };
                self.count = Some(count.clone());
                // The stage it belongs to is the innermost open one, named by
                // its run's transcript line, which no later run reuses. Counts
                // of stages that have closed go here rather than when they
                // close, which keeps `leave` and `enter` about phases alone.
                let owner = self.open.last().map(|open| open.line);
                let open = &self.open;
                self.staged.retain(|(stage, _)| {
                    *stage != owner
                        && stage.is_none_or(|line| open.iter().any(|open| open.line == line))
                });
                self.staged.push((owner, count));
                // Lines grow with depth along the open stack, and the
                // operation's own count, `None`, sorts first.
                self.staged.sort_by_key(|(stage, _)| *stage);
            }
            Event::Fraction { of_whole } => {
                // The kernels guarantee only that a call cannot report outside
                // the range it was given. That the bar never runs backwards is
                // the collector's, because only the collector sees the whole
                // operation.
                let seen = self.fraction.unwrap_or(0.0);
                self.fraction = Some(of_whole.max(seen));
            }
            // A value is for a caller that compares what a kernel reached as
            // it runs; the panel shows phases, messages and counts.
            Event::Value { .. } => {}
        }
    }

    /// Open a phase, claiming the row its fold already has or starting one.
    ///
    /// The row is pushed here rather than when the phase closes, which is what
    /// puts a parent above its children: a `Leave` knows the cost but arrives
    /// after everything it contained.
    fn enter(&mut self, name: &str, depth: u8) {
        // Anything still open at or below this depth cannot enclose this
        // phase, so it was abandoned: `Phase::cancel` emits no `Leave`.
        while self.open.last().is_some_and(|open| open.depth >= depth) {
            self.open.pop();
        }
        let parent = self.open.last().map(|open| open.row);
        let names = self.folds.entry(parent).or_default();
        let row = match names.get(name) {
            Some(&row) => row,
            None => {
                self.rows.push(Detail::Phase {
                    name: name.to_string(),
                    depth,
                    took: Duration::ZERO,
                    cpu: None,
                    note: None,
                    note_last: None,
                    runs: 0,
                });
                let row = self.rows.len() - 1;
                names.insert(name.to_string(), row);
                row
            }
        };
        // This run's own row, whatever the fold did: a phase entered for the
        // fortieth time is the fortieth line of the transcript.
        self.transcript.push(Detail::Phase {
            name: name.to_string(),
            depth,
            took: Duration::ZERO,
            cpu: None,
            note: None,
            note_last: None,
            runs: 1,
        });
        self.open.push(Open {
            depth,
            row,
            line: self.transcript.len() - 1,
            since: Instant::now(),
        });
    }

    /// Close a phase, adding its cost to the row its fold owns.
    fn leave(&mut self, name: &str, depth: u8, took: Duration, note: Option<&str>) {
        // Children that never closed, for the same reason as in `enter`.
        while self.open.last().is_some_and(|open| open.depth > depth) {
            self.open.pop();
        }
        let Some(open) = self.open.last() else { return };
        if open.depth != depth {
            return;
        }
        let row = open.row;
        let line = open.line;
        self.open.pop();
        // The transcript's row is this run alone, so it takes the cost and the
        // note as they came, with nothing to reconcile against another run.
        if let Some(Detail::Phase {
            took: spent,
            note: said,
            ..
        }) = self.transcript.get_mut(line)
        {
            *spent = took;
            *said = note.map(str::to_string);
        }
        let Some(Detail::Phase {
            name: folded,
            took: total,
            note: first,
            note_last: last,
            runs,
            ..
        }) = self.rows.get_mut(row)
        else {
            return;
        };
        debug_assert_eq!(*folded, name, "a phase closed under another's row");
        *total += took;
        *runs += 1;
        // A note is a claim about what the stage did, and one run's words are
        // not true of a folded row unless every run said them. So the row keeps
        // both ends: the first thing any run said, and the last, where the two
        // differ. A run that says nothing is not a disagreement, so a `reused`
        // survives the next silent trip through the loop.
        if let Some(note) = note {
            match first.as_deref() {
                None => *first = Some(note.to_string()),
                Some(said) if said == note => *last = None,
                Some(_) => *last = Some(note.to_string()),
            }
        }
    }

    /// See [`Collector::counts`].
    fn counts(&self) -> Vec<StageCount> {
        let open: Vec<StageCount> = self
            .staged
            .iter()
            .filter(|(stage, _)| {
                stage.is_none_or(|line| self.open.iter().any(|open| open.line == line))
            })
            .map(|(stage, count)| StageCount {
                count: count.clone(),
                // A stage opened after this one's run and still open is inside
                // it, since the open stack nests and lines grow along it.
                under_way: self
                    .open
                    .iter()
                    .any(|open| stage.is_none_or(|line| open.line > line)),
            })
            .collect();
        match (open.is_empty(), &self.count) {
            (true, Some(newest)) => vec![StageCount {
                count: newest.clone(),
                under_way: false,
            }],
            _ => open,
        }
    }

    /// The transcript so far, copied, with every open phase carrying the time
    /// it has been open.
    ///
    /// Unfolded, which is the difference between this and what
    /// [`State::take`] hands the entry: a reader watching an operation is
    /// watching it *happen*, so each round is its own row with the cost that
    /// round took and the note that round gave. Nothing is summed and no note
    /// is merged, because a summary of something the reader is watching
    /// unfold is a summary of something they can already see.
    fn live(&self) -> Live {
        let mut rows = self.transcript.clone();
        for open in &self.open {
            if let Some(Detail::Phase { took, .. }) = rows.get_mut(open.line) {
                *took = open.since.elapsed();
            }
        }
        Live {
            open: self.open.iter().map(|open| open.line).collect(),
            rows,
        }
    }

    /// Everything recorded, leaving the state empty.
    ///
    /// A phase that was entered and never left is dropped. The row exists
    /// because a row is claimed on the way in, which is what puts a parent
    /// above the children it contains, but `Phase::cancel` says the phase
    /// did not run and a row reading zero runs in zero time is noise rather
    /// than a finding. Anything it did contain keeps its own row, which is
    /// the honest reading: that work happened.
    fn take(&mut self) -> Vec<Detail> {
        self.open.clear();
        self.folds.clear();
        self.transcript.clear();
        let mut rows = std::mem::take(&mut self.rows);
        rows.retain(|row| !matches!(row, Detail::Phase { runs: 0, .. }));
        rows
    }
}
