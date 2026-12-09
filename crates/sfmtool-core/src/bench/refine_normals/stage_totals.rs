// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The time each stage of the points' steps took, summed over every point, for
//! a detailed run: `specs/core/bench/refine-normals.md` § "Stages and
//! progress".
//!
//! Each point's step reports through a [`Progress::tapped`] copy of the loop's
//! phase whose tap is a [`PointStages`]: it keeps, for each phase path the step
//! opened (`masked plane normal` › `rounds` › `crops`), how many times the
//! phase closed and the wall time it stood for, and drops every other event.
//! After the step the point's totals are added to the run's [`StageTotals`]
//! under one lock, and after the loop [`StageTotals::report`] sends them on as
//! closed phases under the loop's own, each with its summed time and how many
//! times it ran.
//!
//! The run's `write back` stage sums the same way: the calls that carry the
//! patch surfaces and render and read the written points again report
//! through one [`PointStages`] tap, which keeps their phases, a `render …`
//! for each view of each point among them, and passes every other event on,
//! and the sums are sent under `write back` ([`StageTotals::report_as`]).
//!
//! The times are wall time on whichever worker thread the phase ran,
//! summed: `std` reads no per-thread CPU clock, and this crate's progress
//! depends on `std` alone. With the points' steps running on every thread at
//! once, the sums exceed the loop's own wall time, by up to the thread count.

use std::sync::Mutex;
use std::time::Duration;

use crate::progress::{Event, Progress};
use crate::progress_info;

/// One phase path's total.
#[derive(Debug, Clone, PartialEq)]
struct Stage {
    /// The names of the phases from the step's outermost to this one.
    path: Vec<String>,
    /// The depth the phase was reported at.
    depth: u8,
    /// The wall time it stood for, summed.
    took: Duration,
    /// How many times it closed.
    runs: u64,
}

/// A list of [`Stage`]s, each path once, in the order their first phases
/// opened.
#[derive(Debug, Default)]
struct Stages(Vec<Stage>);

impl Stages {
    /// The stage of `path` at `depth`, added where it is new.
    fn entry(&mut self, path: Vec<String>, depth: u8) -> &mut Stage {
        let found = self
            .0
            .iter()
            .position(|s| s.depth == depth && s.path == path);
        let i = match found {
            Some(i) => i,
            None => {
                self.0.push(Stage {
                    path,
                    depth,
                    took: Duration::ZERO,
                    runs: 0,
                });
                self.0.len() - 1
            }
        };
        &mut self.0[i]
    }
}

/// What one point's step reported, as its tap keeps it.
#[derive(Default)]
struct PointState {
    /// The name of the phase open at each depth, where one is.
    open: Vec<Option<String>>,
    stages: Stages,
}

impl PointState {
    /// The path of a phase named `name` opened at `depth`: the names open
    /// above it, then its own.
    fn path(&self, name: &str, depth: u8) -> Vec<String> {
        let d = usize::from(depth).min(self.open.len());
        self.open[..d]
            .iter()
            .flatten()
            .cloned()
            .chain(std::iter::once(name.to_string()))
            .collect()
    }
}

/// The tap one point's step reports through: it keeps its phases' totals.
///
/// The step's own parallel work reports from several threads into it, so it
/// is under a lock. Phases opened at one depth at once, on several threads,
/// are kept right only where none of them opens a phase inside it under a
/// name of its own, as a view's render does not.
#[derive(Default)]
pub(super) struct PointStages(Mutex<PointState>);

impl PointStages {
    /// Keep what `event` says about a phase; drop every other event.
    pub(super) fn record(&self, event: Event<'_>) {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match event {
            Event::Enter { phase, depth } => {
                let d = usize::from(depth);
                state.open.truncate(d);
                state.open.resize(d, None);
                state.open.push(Some(phase.to_string()));
                let path = state.path(phase, depth);
                state.stages.entry(path, depth);
            }
            Event::Leave {
                phase, depth, took, ..
            } => {
                let path = state.path(phase, depth);
                let stage = state.stages.entry(path, depth);
                stage.took += took;
                stage.runs += 1;
            }
            _ => {}
        }
    }
}

/// The run's totals over every point's step.
#[derive(Default)]
pub(super) struct StageTotals {
    stages: Mutex<Stages>,
    points: Mutex<u64>,
}

impl StageTotals {
    /// Add one point's totals.
    pub(super) fn add(&self, point: PointStages) {
        let point = point.0.into_inner().unwrap_or_else(|e| e.into_inner());
        let mut stages = self.stages.lock().unwrap_or_else(|e| e.into_inner());
        for stage in point.stages.0 {
            let total = stages.entry(stage.path, stage.depth);
            total.took += stage.took;
            total.runs += stage.runs;
        }
        *self.points.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    }

    /// Send the totals to `progress`, the loop's phase: a message saying
    /// what they are, then each stage as a phase that has closed, nested as
    /// the steps nested it, with its summed time and a note of how many times
    /// it ran. Nothing where no step opened a phase.
    pub(super) fn report(self, progress: &Progress<'_>) {
        let points = match *self.points.lock().unwrap_or_else(|e| e.into_inner()) {
            1 => "1 point".to_string(),
            n => format!("{n} points"),
        };
        self.report_as(
            progress,
            format_args!("the points' steps' wall times summed over {points}"),
        );
    }

    /// [`Self::report`] for totals that are `what`, which the message names:
    /// `the stages below are {what} on every worker thread, …`.
    pub(super) fn report_as(self, progress: &Progress<'_>, what: std::fmt::Arguments<'_>) {
        let stages = self
            .stages
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if stages.is_empty() {
            return;
        }
        progress_info!(
            progress,
            "the stages below are {what} on every worker thread, so together they can exceed \
             the run's own time"
        );
        let roots: Vec<usize> = (0..stages.len())
            .filter(|&i| stages[i].path.len() == 1)
            .collect();
        for root in roots {
            send(&stages, root, progress);
        }
    }
}

/// Send stage `i` and, inside it, the stages one name below it, in the order
/// they first opened.
fn send(stages: &[Stage], i: usize, progress: &Progress<'_>) {
    let stage = &stages[i];
    let name = stage.path.last().map_or("", String::as_str);
    progress.forward(Event::Enter {
        phase: name,
        depth: stage.depth,
    });
    for j in 0..stages.len() {
        let child = &stages[j];
        if child.path.len() == stage.path.len() + 1 && child.path.starts_with(&stage.path) {
            send(stages, j, progress);
        }
    }
    let note = if stage.runs == 1 {
        "1 run".to_string()
    } else {
        format!("{} runs", stage.runs)
    };
    progress.forward(Event::Leave {
        phase: name,
        depth: stage.depth,
        took: stage.took,
        note: Some(&note),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Two points' phases, one with a child the other lacks, are summed by
    /// path and sent nested in the order they first opened, each with its
    /// runs.
    #[test]
    fn the_points_phases_are_summed_by_path_and_sent_nested() {
        let totals = StageTotals::default();
        for (outer_ms, inner) in [(10, Some(4)), (20, None)] {
            let point = PointStages::default();
            let ms = Duration::from_millis;
            point.record(Event::Enter {
                phase: "step",
                depth: 1,
            });
            if let Some(inner) = inner {
                point.record(Event::Enter {
                    phase: "inner",
                    depth: 2,
                });
                point.record(Event::Leave {
                    phase: "inner",
                    depth: 2,
                    took: ms(inner),
                    note: None,
                });
            }
            point.record(Event::Leave {
                phase: "step",
                depth: 1,
                took: ms(outer_ms),
                note: None,
            });
            totals.add(point);
        }
        let seen = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| match event {
            Event::Enter { phase, depth } => {
                seen.lock().unwrap().push(format!("enter {phase} {depth}"));
            }
            Event::Leave {
                phase,
                depth,
                took,
                note,
            } => seen.lock().unwrap().push(format!(
                "leave {phase} {depth} {} ms {}",
                took.as_millis(),
                note.unwrap_or("")
            )),
            Event::Message { text, .. } => {
                assert!(text.contains("2 points"), "{text}");
            }
            _ => {}
        };
        totals.report(&Progress::to(&sink));
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "enter step 1",
                "enter inner 2",
                "leave inner 2 4 ms 1 run",
                "leave step 1 30 ms 2 runs",
            ]
        );
    }
}
