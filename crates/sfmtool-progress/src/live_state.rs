// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`LiveState`]: what a collector keeps of what an operation is doing now
//! and how far along it is, for a caller that reads it while the operation
//! runs.

use crate::Event;

/// How far along an operation said it was, in its own unit: an owned
/// [`Event::Count`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Count {
    /// How many are behind it.
    pub done: u64,
    /// How many there are in total, when the operation knows.
    pub total: Option<u64>,
    /// What is being counted, singular: `"image"`, `"iteration"`.
    pub unit: String,
}

/// One stage's newest count, as [`LiveState::counts`] lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageCount {
    /// The count as the stage reported it.
    pub count: Count,
    /// Whether a stage is open inside the one that reported it: a solve
    /// that has counted four rounds done and has its fifth round open is
    /// under way on the fifth. False between rounds, and for the newest count
    /// standing in for a stage that has closed.
    pub under_way: bool,
}

/// One phase entered and not yet left.
#[derive(Debug, Clone, Copy)]
struct Stage {
    /// The depth the opening [`Event::Enter`] carried.
    depth: u8,
    /// Which run of a phase this is, counted over the operation, so that a
    /// stage entered again is a stage of its own. Runs grow with depth along
    /// the open stack, since a stage is entered after the stages around it.
    run: u64,
}

/// The live state of one operation: the newest count of any unit, the newest
/// count of each open stage, the greatest fraction seen and the latest
/// status. Every event goes to [`Self::record`]; the readers say what is
/// kept.
///
/// The state a panel or a script reads while an operation runs, kept the same
/// way for each of them: the viewer's collector and the Python binding's both
/// keep one. It is the collector's half of the guarantee that a fraction
/// never runs backwards (see the crate documentation): [`Self::fraction`] is
/// the greatest fraction recorded.
///
/// The open stages are followed from the [`Event::Enter`] and [`Event::Leave`]
/// events alone, by depth: an event is inside the innermost stage open at a
/// smaller depth. That holds for an operation that reports its phases from one
/// thread at a time. Under phases opened on several threads at once a count
/// can be given to the wrong stage; the depths stay right.
///
/// ```
/// use sfmtool_progress::{Event, LiveState, Progress};
/// use std::sync::Mutex;
///
/// let live = Mutex::new(LiveState::new());
/// let sink = |event: Event<'_>| live.lock().unwrap().record(event);
/// let progress = Progress::to(&sink);
/// progress.count(1, Some(4), "round");
/// let round = progress.phase("round");
/// round.count(7, None, "iteration");
/// let live = live.lock().unwrap();
/// assert_eq!(live.count().unwrap().unit, "iteration");
/// let counts = live.counts();
/// assert_eq!(counts.len(), 2);
/// assert!(counts[0].under_way);
/// assert_eq!(live.fraction(), Some(0.25));
/// ```
#[derive(Debug, Clone, Default)]
pub struct LiveState {
    /// The stages entered and not yet left, innermost last.
    open: Vec<Stage>,
    /// The run the next stage entered gets.
    next_run: u64,
    status: Option<String>,
    count: Option<Count>,
    /// The newest count of each stage that reported one, keyed by that
    /// stage's run, `None` for a count reported outside every phase.
    staged: Vec<(Option<u64>, Count)>,
    fraction: Option<f32>,
}

impl LiveState {
    /// An operation that has reported nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep what `event` says about the live state. Messages and values are
    /// not kept.
    pub fn record(&mut self, event: Event<'_>) {
        match event {
            Event::Enter { depth, .. } => {
                // Anything still open at or below this depth cannot enclose
                // this phase, so it was abandoned: `Phase::cancel` emits no
                // `Leave`.
                while self.open.last().is_some_and(|open| open.depth >= depth) {
                    self.open.pop();
                }
                self.open.push(Stage {
                    depth,
                    run: self.next_run,
                });
                self.next_run += 1;
            }
            Event::Leave { depth, .. } => {
                // Stages inside it that never closed, for the same reason.
                while self.open.last().is_some_and(|open| open.depth > depth) {
                    self.open.pop();
                }
                if self.open.last().is_some_and(|open| open.depth == depth) {
                    self.open.pop();
                }
            }
            Event::Status { text } => self.status = Some(text.to_string()),
            Event::Count { done, total, unit } => {
                let count = Count {
                    done,
                    total,
                    unit: unit.to_string(),
                };
                self.count = Some(count.clone());
                // The stage it belongs to is the innermost open one. Counts of
                // stages that have closed go here rather than when they close,
                // which keeps the phase events about the open stack alone.
                let owner = self.open.last().map(|open| open.run);
                let open = &self.open;
                self.staged.retain(|(stage, _)| {
                    *stage != owner && stage.is_none_or(|run| open.iter().any(|o| o.run == run))
                });
                self.staged.push((owner, count));
                // Runs grow with depth along the open stack, and the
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
            Event::Message { .. } | Event::Value { .. } => {}
        }
    }

    /// What the operation last said it was doing, if anything.
    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    /// The newest count the operation reported, of any unit, if any.
    pub fn count(&self) -> Option<&Count> {
        self.count.as_ref()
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
    pub fn counts(&self) -> Vec<StageCount> {
        let open: Vec<StageCount> = self
            .staged
            .iter()
            .filter(|(stage, _)| {
                stage.is_none_or(|run| self.open.iter().any(|open| open.run == run))
            })
            .map(|(stage, count)| StageCount {
                count: count.clone(),
                // A stage entered after this one's run and still open is
                // inside it, since the open stack nests and runs grow along
                // it.
                under_way: self
                    .open
                    .iter()
                    .any(|open| stage.is_none_or(|run| open.run > run)),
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

    /// How far along the operation is, in `0.0..=1.0` of the whole: the
    /// greatest fraction it reported, if it has reported one.
    pub fn fraction(&self) -> Option<f32> {
        self.fraction
    }
}
