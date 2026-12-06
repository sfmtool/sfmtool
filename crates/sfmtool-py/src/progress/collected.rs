// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a Python `Progress`'s operation has kept, and `Collected`, one
//! reading of it, with the classes its readers return: `Count`,
//! `StageCount` and `LoggedPhase`.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::progress::{Count, Event, LiveState, LoggedPhase, PhaseLog, StageCount};

use super::event::{level_word, quoted};

/// Everything one operation's collector keeps, behind the one mutex that
/// `Progress.collected()` takes to copy it: the live state the viewer's
/// collector keeps ([`LiveState`]), the latest value of each name, in the
/// order the names were first reported, and the phase log.
pub(super) struct Kept {
    live: LiveState,
    values: Vec<(String, f64)>,
    log: PhaseLog,
    /// The phases `log` had closed when a reading last asked, shared with
    /// every reading taken since, or `None` once another phase has closed.
    /// Only a `Leave` changes them: an `Enter` opens a phase and a message
    /// lands in an open one. A reading then copies a pointer under the lock
    /// rather than every phase; the copy is made once per phase closed, by
    /// the first reading after it.
    closed: Option<Arc<Vec<LoggedPhase>>>,
}

impl Kept {
    /// An operation that has reported nothing, whose phase starts count from
    /// now.
    pub(super) fn new() -> Self {
        Kept {
            live: LiveState::new(),
            values: Vec::new(),
            log: PhaseLog::new(),
            closed: None,
        }
    }

    /// Keep what `event` says.
    pub(super) fn record(&mut self, event: Event<'_>) {
        self.live.record(event);
        match event {
            Event::Value { name, value } => {
                match self.values.iter_mut().find(|(kept, _)| kept == name) {
                    Some((_, kept)) => *kept = value,
                    None => self.values.push((name.to_string(), value)),
                }
            }
            Event::Leave { .. } => {
                self.log.record(event);
                self.closed = None;
            }
            Event::Enter { .. } | Event::Message { .. } => self.log.record(event),
            Event::Status { .. } | Event::Count { .. } | Event::Fraction { .. } => {}
        }
    }

    /// A copy of everything kept, which owns what it holds or shares it
    /// read-only.
    pub(super) fn collected(&mut self) -> PyCollected {
        let log = &self.log;
        let phases = Arc::clone(self.closed.get_or_insert_with(|| Arc::new(log.phases())));
        PyCollected {
            count: self.live.count().cloned(),
            counts: self.live.counts(),
            fraction: self.live.fraction(),
            status: self.live.status().map(str::to_string),
            values: self.values.clone(),
            phases,
        }
    }
}

/// What an operation's collector had kept at one moment, copied in one step:
/// its count, its stage counts, its fraction, its status, its values and its
/// phases all belong to that moment. ``Progress.collected()`` returns one; a
/// caller that polls takes a new one each time.
///
/// Its readers are the viewer collector's, which keeps counts, fractions and
/// statuses the same way: ``count()``, ``counts()``, ``fraction()`` and
/// ``status()``, and beside them ``values()`` and ``phases()``.
#[pyclass(name = "Collected", module = "sfmtool.progress", frozen)]
pub(crate) struct PyCollected {
    count: Option<Count>,
    counts: Vec<StageCount>,
    fraction: Option<f32>,
    status: Option<String>,
    values: Vec<(String, f64)>,
    phases: Arc<Vec<LoggedPhase>>,
}

#[pymethods]
impl PyCollected {
    /// The newest count the operation reported, of any unit, as a ``Count``,
    /// or ``None`` before any.
    fn count(&self) -> Option<PyCount> {
        self.count.as_ref().map(PyCount::from)
    }

    /// The newest count of each stage that reported one and is still open,
    /// outermost first, as a list of ``StageCount``. A count belongs to the
    /// stage that was innermost when it arrived (the top of the operation
    /// when no phase was open) and goes when that stage closes. Where no
    /// stage that counted is still open, the list is the newest count alone.
    fn counts(&self) -> Vec<PyStageCount> {
        self.counts
            .iter()
            .map(|staged| PyStageCount {
                count: PyCount::from(&staged.count),
                under_way: staged.under_way,
            })
            .collect()
    }

    /// The greatest fraction of the whole operation reported, in
    /// ``0.0..=1.0``, or ``None`` before any.
    fn fraction(&self) -> Option<f32> {
        self.fraction
    }

    /// The latest status message, or ``None`` before any.
    fn status(&self) -> Option<String> {
        self.status.clone()
    }

    /// The latest value reported under each name, as a dict in the order the
    /// names were first reported.
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let values = PyDict::new(py);
        for (name, value) in &self.values {
            values.set_item(name, value)?;
        }
        Ok(values)
    }

    /// The phases the operation had closed, as a list of ``LoggedPhase``, in
    /// the order they were entered, a phase before the phases inside it. A
    /// phase that was abandoned, or is still open, is not in it.
    fn phases(&self) -> Vec<PyLoggedPhase> {
        self.phases.iter().map(PyLoggedPhase::from).collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Collected(count={}, fraction={}, status={}, {} values, {} phases)",
            match &self.count {
                Some(count) => PyCount::from(count).__repr__(py)?,
                None => "None".to_string(),
            },
            self.fraction
                .map_or("None".to_string(), |fraction| fraction.to_string()),
            match &self.status {
                Some(status) => quoted(py, status)?,
                None => "None".to_string(),
            },
            self.values.len(),
            self.phases.len()
        ))
    }
}

/// How far along an operation said it was, in its own unit: ``done``, the
/// ``total`` when the operation knows it (``None`` otherwise), and the
/// ``unit``, singular (``"image"``, ``"iteration"``).
#[pyclass(name = "Count", module = "sfmtool.progress", frozen, eq)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PyCount {
    #[pyo3(get)]
    done: u64,
    #[pyo3(get)]
    total: Option<u64>,
    #[pyo3(get)]
    unit: String,
}

impl From<&Count> for PyCount {
    fn from(count: &Count) -> Self {
        PyCount {
            done: count.done,
            total: count.total,
            unit: count.unit.clone(),
        }
    }
}

#[pymethods]
impl PyCount {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Count(done={}, total={}, unit={})",
            self.done,
            self.total
                .map_or("None".to_string(), |total| total.to_string()),
            quoted(py, &self.unit)?
        ))
    }
}

/// One stage's newest count, as ``Collected.counts()`` lists it: the
/// ``count``, a ``Count``, and ``under_way``, true while a stage is open
/// inside the one that reported it (a solve that has counted four rounds and
/// has its fifth open is under way on the fifth), and false for the newest
/// count standing in for a stage that has closed.
#[pyclass(name = "StageCount", module = "sfmtool.progress", frozen, eq)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PyStageCount {
    #[pyo3(get)]
    count: PyCount,
    #[pyo3(get)]
    under_way: bool,
}

#[pymethods]
impl PyStageCount {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "StageCount(count={}, under_way={})",
            self.count.__repr__(py)?,
            if self.under_way { "True" } else { "False" }
        ))
    }
}

/// One phase the operation closed: its ``name``, its ``depth`` (0 for a
/// phase opened at the top), its ``note`` (``None`` when it was given none),
/// ``start_s`` (seconds from when the top ``Progress`` was made to the
/// phase's entry), ``duration_s`` (seconds) and ``messages``, a list of
/// ``(level, text)`` pairs for the messages emitted inside it and not inside
/// a phase within it.
#[pyclass(name = "LoggedPhase", module = "sfmtool.progress", frozen)]
pub(crate) struct PyLoggedPhase {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    depth: u8,
    #[pyo3(get)]
    note: Option<String>,
    #[pyo3(get)]
    start_s: f64,
    #[pyo3(get)]
    duration_s: f64,
    #[pyo3(get)]
    messages: Vec<(&'static str, String)>,
}

impl From<&LoggedPhase> for PyLoggedPhase {
    fn from(phase: &LoggedPhase) -> Self {
        PyLoggedPhase {
            name: phase.name.clone(),
            depth: phase.depth,
            note: phase.note.clone(),
            start_s: phase.start.as_secs_f64(),
            duration_s: phase.took.as_secs_f64(),
            messages: phase
                .messages
                .iter()
                .map(|(level, text)| (level_word(*level), text.clone()))
                .collect(),
        }
    }
}

#[pymethods]
impl PyLoggedPhase {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "LoggedPhase(name={}, depth={}, duration_s={})",
            quoted(py, &self.name)?,
            self.depth,
            self.duration_s
        ))
    }
}
