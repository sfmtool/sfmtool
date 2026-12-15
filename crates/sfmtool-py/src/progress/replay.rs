// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `_replay`: a binding that runs a Rust function reporting a scripted
//! sequence through [`run`](fn@super::run), so that tests can drive `run`
//! without a real binding.
//!
//! Internal (its name has a leading `_`), and here rather than in a module of
//! its own because it exists to exercise this module: it is what
//! `tests/rust_bindings/progress/` calls. No caller outside the tests uses it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use sfmtool_core::progress::{progress_note, Cancelled, Event, Level, Phase, Progress};

use super::event::{parse_level, PyEvent};
use super::run::cancelled_err;
use super::PyProgress;
use super::{lock, run, Watch};

/// One step of a script, owned so that the phases it opens can borrow their
/// names for the length of the run.
enum Step {
    Enter(String),
    DetailEnter(String),
    Leave(Option<String>),
    Abandon,
    Message(Level, String),
    Status(String),
    Count(u64, Option<u64>, String),
    Fraction(f32),
    Value(String, f64),
    Sleep(Duration),
    /// Wait until the run is cancelled, which ends it, or until the duration
    /// has passed, when the run goes on.
    WaitCancelled(Duration),
    /// `count(i, n, unit)` and `value(unit, i)` for each `i` in `1..=n`,
    /// with no check of the cancel flag between them.
    Counts(u64, String),
}

/// The step `item` names, checking that the script so far leaves a phase
/// open for a `Leave` or an abandon to close.
fn parse_step(item: &Bound<'_, PyAny>, open: &mut usize) -> PyResult<Step> {
    if let Ok(event) = item.extract::<PyRef<'_, PyEvent>>() {
        return Ok(match &*event {
            PyEvent::Enter { phase, .. } => {
                *open += 1;
                Step::Enter(phase.clone())
            }
            PyEvent::Leave { note, .. } => {
                close_one(open)?;
                Step::Leave(note.clone())
            }
            PyEvent::Message { level, text, .. } => {
                Step::Message(parse_level(level)?, text.clone())
            }
            PyEvent::Status { text } => Step::Status(text.clone()),
            PyEvent::Count { done, total, unit } => Step::Count(*done, *total, unit.clone()),
            PyEvent::Fraction { of_whole } => Step::Fraction(*of_whole),
            PyEvent::Value { name, value } => Step::Value(name.clone(), *value),
        });
    }
    let tuple = item.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err("a script step is an Event or a tuple such as (\"sleep\", 0.01)")
    })?;
    let word: String = tuple.get_item(0)?.extract()?;
    match (word.as_str(), tuple.len()) {
        ("detail_phase", 2) => {
            *open += 1;
            Ok(Step::DetailEnter(tuple.get_item(1)?.extract()?))
        }
        ("abandon", 1) => {
            close_one(open)?;
            Ok(Step::Abandon)
        }
        ("sleep", 2) => {
            let seconds: f64 = tuple.get_item(1)?.extract()?;
            Duration::try_from_secs_f64(seconds)
                .map(Step::Sleep)
                .map_err(|_| PyValueError::new_err(format!("cannot sleep {seconds:?} s")))
        }
        ("wait_cancelled", 2) => {
            let seconds: f64 = tuple.get_item(1)?.extract()?;
            Duration::try_from_secs_f64(seconds)
                .map(Step::WaitCancelled)
                .map_err(|_| PyValueError::new_err(format!("cannot wait {seconds:?} s")))
        }
        ("counts", 3) => Ok(Step::Counts(
            tuple.get_item(1)?.extract()?,
            tuple.get_item(2)?.extract()?,
        )),
        _ => Err(PyValueError::new_err(format!(
            "unknown script step {word:?} with {} items",
            tuple.len()
        ))),
    }
}

fn close_one(open: &mut usize) -> PyResult<()> {
    *open = open
        .checked_sub(1)
        .ok_or_else(|| PyValueError::new_err("a script closes a phase it did not open"))?;
    Ok(())
}

/// Report `script` through `progress`, checking the cancel flag before each
/// step, and return how many steps ran. The phases still open at the end, or
/// when the run is cancelled, close innermost first.
fn play<'p>(script: &'p [Step], progress: &Progress<'p>) -> Result<u64, Cancelled> {
    let mut open: Vec<Phase<'p>> = Vec::new();
    let played = play_steps(script, progress, &mut open);
    while let Some(phase) = open.pop() {
        drop(phase);
    }
    played
}

fn play_steps<'p>(
    script: &'p [Step],
    progress: &Progress<'p>,
    open: &mut Vec<Phase<'p>>,
) -> Result<u64, Cancelled> {
    let mut played = 0;
    for step in script {
        progress.check_cancel()?;
        let top = open.last().map_or(*progress, |phase| **phase);
        match step {
            Step::Enter(name) => open.push(top.phase(name)),
            Step::DetailEnter(name) => open.push(top.detail_phase(name)),
            Step::Leave(note) => {
                if let Some(mut phase) = open.pop() {
                    if let Some(note) = note {
                        progress_note!(phase, "{note}");
                    }
                }
            }
            Step::Abandon => {
                if let Some(phase) = open.pop() {
                    phase.cancel();
                }
            }
            Step::Message(level, text) => top.message(*level, format_args!("{text}")),
            Step::Status(text) => top.set_status_message(format_args!("{text}")),
            Step::Count(done, total, unit) => top.count(*done, *total, unit),
            Step::Fraction(f) => top.set_fraction(*f),
            Step::Value(name, value) => top.value(name, *value),
            Step::Sleep(duration) => std::thread::sleep(*duration),
            Step::WaitCancelled(limit) => {
                let start = Instant::now();
                while !progress.is_cancelled() && start.elapsed() < *limit {
                    std::thread::sleep(Duration::from_millis(1));
                }
                progress.check_cancel()?;
            }
            Step::Counts(n, unit) => {
                for i in 1..=*n {
                    top.count(i, Some(*n), unit);
                    top.value(unit, i as f64);
                }
            }
        }
        played += 1;
    }
    Ok(played)
}

/// Report each of `scripts` through `progress`, as a binding's core call
/// would, and return how many steps ran in all. Test support for
/// `sfmtool.progress`: internal, and called only by its tests.
///
/// A script is a list of steps, each an ``Event`` to report or a tuple:
///
/// - ``Event.Enter(phase, depth)`` opens a phase named ``phase`` inside the
///   innermost open one (``depth`` is not read), ``("detail_phase", name)``
///   opens a detail phase, ``Event.Leave(..., note)`` closes the innermost
///   with ``note``, and ``("abandon",)`` abandons it;
/// - ``Event.Message``, ``Event.Status``, ``Event.Count``, ``Event.Value``
///   report the same at the innermost open phase, and
///   ``Event.Fraction(f)`` reports ``f`` as that phase's own fraction;
/// - ``("sleep", seconds)`` sleeps;
/// - ``("wait_cancelled", seconds)`` waits until the run is cancelled, which
///   ends it there, or until ``seconds`` have passed, when the run goes on;
/// - ``("counts", n, unit)`` reports ``count(i, n, unit)`` and
///   ``value(unit, i)`` for each ``i`` from 1 to ``n``, as fast as it can.
///
/// The cancel flag is checked before each step; a cancelled run raises
/// ``InterruptedError``. With ``on_pool``, each script runs as its own task
/// on the rayon pool, at once; otherwise they run one after the other on the
/// thread ``run`` gives the call. ``watch`` is ``"events"`` or ``"polled"``,
/// the binding's choice of when Ctrl+C is answered. ``noop_sink`` runs the
/// scripts under a Rust ``Progress`` whose sink does nothing, without
/// ``run``, for a measurement to compare against; it takes no ``progress``.
#[pyfunction(name = "_replay")]
#[pyo3(signature = (scripts, progress=None, *, on_pool=false, watch="events", noop_sink=false))]
pub(super) fn replay(
    py: Python<'_>,
    scripts: Vec<Vec<Bound<'_, PyAny>>>,
    progress: Option<PyRef<'_, PyProgress>>,
    on_pool: bool,
    watch: &str,
    noop_sink: bool,
) -> PyResult<u64> {
    let watch = match watch {
        "events" => Watch::AtEvents,
        "polled" => Watch::Polled,
        other => {
            return Err(PyValueError::new_err(format!(
                "watch must be \"events\" or \"polled\", not {other:?}"
            )))
        }
    };
    let scripts = scripts
        .iter()
        .map(|script| {
            let mut open = 0;
            script
                .iter()
                .map(|item| parse_step(item, &mut open))
                .collect::<PyResult<Vec<Step>>>()
        })
        .collect::<PyResult<Vec<Vec<Step>>>>()?;
    let play_all = |progress: &Progress<'_>| -> Result<u64, Cancelled> {
        if on_pool {
            // A task each, spawned in a scope, which runs on the pool's
            // workers: a parallel iterator over one script would run it on
            // the calling thread.
            let played = Mutex::new(Vec::new());
            rayon::scope(|scope| {
                for script in &scripts {
                    let played = &played;
                    scope.spawn(move |_| {
                        let result = play(script, progress);
                        lock(played).push(result);
                    });
                }
            });
            let played = played.into_inner().unwrap_or_else(|p| p.into_inner());
            played.into_iter().sum()
        } else {
            scripts
                .iter()
                .try_fold(0, |sum, script| Ok(sum + play(script, progress)?))
        }
    };
    let played = if noop_sink {
        if progress.is_some() {
            return Err(PyValueError::new_err("noop_sink takes no progress"));
        }
        let noop = |_: Event<'_>| {};
        py.detach(|| play_all(&Progress::to(&noop)))
    } else {
        run(py, progress.as_deref(), watch, play_all)?
    };
    played.map_err(cancelled_err)
}
