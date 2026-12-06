// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Event`: one thing a computation said, as Python's handler receives it.

use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use sfmtool_core::progress::{Event, Level};

/// One thing a computation said, as a handler receives it: a variant for
/// each of the Rust ``Event``'s, with its field names.
///
/// ``Event.Enter(phase, depth)``, ``Event.Leave(phase, depth, took_s, note)``,
/// ``Event.Message(level, depth, text)``, ``Event.Status(text)``,
/// ``Event.Count(done, total, unit)``, ``Event.Fraction(of_whole)`` and
/// ``Event.Value(name, value)``. Each variant is a class of its own and a
/// subclass of ``Event``, so ``isinstance(e, Event)`` holds for every event
/// and ``match`` picks the kind, by keyword or by position. ``took_s`` is the
/// phase's time in seconds, ``level`` is ``"info"`` or ``"warn"``, and
/// ``of_whole`` is the fraction of the whole operation, already mapped out of
/// the reporting call's range.
///
/// An event is an owned copy of what the computation reported. Events compare
/// equal when their variant and fields do.
#[pyclass(name = "Event", module = "sfmtool.progress", frozen, eq)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PyEvent {
    /// A phase opened.
    Enter { phase: String, depth: u8 },
    /// A phase closed, with what it cost and what it said it did.
    Leave {
        phase: String,
        depth: u8,
        took_s: f64,
        note: Option<String>,
    },
    /// Something worth reading, at the depth of the phase it was said inside.
    Message {
        level: String,
        depth: u8,
        text: String,
    },
    /// What the operation is doing now; replaces the last status.
    Status { text: String },
    /// How far along, in the reporting call's own unit.
    Count {
        done: u64,
        total: Option<u64>,
        unit: String,
    },
    /// Where the bar sits, as a fraction of the whole operation.
    Fraction { of_whole: f32 },
    /// A number the computation reached, under the name it gives it.
    Value { name: String, value: f64 },
}

/// The word a Python caller uses for `level`.
pub(crate) fn level_word(level: Level) -> &'static str {
    match level {
        Level::Info => "info",
        Level::Warn => "warn",
    }
}

/// The level `word` names, `ValueError` for any other word.
pub(crate) fn parse_level(word: &str) -> PyResult<Level> {
    match word {
        "info" => Ok(Level::Info),
        "warn" => Ok(Level::Warn),
        other => Err(PyValueError::new_err(format!(
            "level must be \"info\" or \"warn\", not {other:?}"
        ))),
    }
}

impl From<Event<'_>> for PyEvent {
    fn from(event: Event<'_>) -> Self {
        match event {
            Event::Enter { phase, depth } => PyEvent::Enter {
                phase: phase.to_string(),
                depth,
            },
            Event::Leave {
                phase,
                depth,
                took,
                note,
            } => PyEvent::Leave {
                phase: phase.to_string(),
                depth,
                took_s: took.as_secs_f64(),
                note: note.map(str::to_string),
            },
            Event::Message { level, depth, text } => PyEvent::Message {
                level: level_word(level).to_string(),
                depth,
                text: text.to_string(),
            },
            Event::Status { text } => PyEvent::Status {
                text: text.to_string(),
            },
            Event::Count { done, total, unit } => PyEvent::Count {
                done,
                total,
                unit: unit.to_string(),
            },
            Event::Fraction { of_whole } => PyEvent::Fraction { of_whole },
            Event::Value { name, value } => PyEvent::Value {
                name: name.to_string(),
                value,
            },
        }
    }
}

impl PyEvent {
    /// Call `f` with this event as the Rust `Event` it stands for, borrowing
    /// its text. `ValueError` for a level other than `"info"` or `"warn"`,
    /// and for a `took_s` that is negative, not finite or too large to be a
    /// duration, which only an event made in Python can have.
    pub(crate) fn with_rust<R>(&self, f: impl FnOnce(Event<'_>) -> R) -> PyResult<R> {
        let event = match self {
            PyEvent::Enter { phase, depth } => Event::Enter {
                phase,
                depth: *depth,
            },
            PyEvent::Leave {
                phase,
                depth,
                took_s,
                note,
            } => Event::Leave {
                phase,
                depth: *depth,
                took: Duration::try_from_secs_f64(*took_s).map_err(|_| {
                    PyValueError::new_err(format!(
                        "took_s must be a finite number of seconds, at least 0, not {took_s:?}"
                    ))
                })?,
                note: note.as_deref(),
            },
            PyEvent::Message { level, depth, text } => Event::Message {
                level: parse_level(level)?,
                depth: *depth,
                text,
            },
            PyEvent::Status { text } => Event::Status { text },
            PyEvent::Count { done, total, unit } => Event::Count {
                done: *done,
                total: *total,
                unit,
            },
            PyEvent::Fraction { of_whole } => Event::Fraction {
                of_whole: *of_whole,
            },
            PyEvent::Value { name, value } => Event::Value {
                name,
                value: *value,
            },
        };
        Ok(f(event))
    }
}

/// Python's `repr` of a string, for the `repr` of an event or a reading.
pub(super) fn quoted(py: Python<'_>, text: &str) -> PyResult<String> {
    Ok(PyString::new(py, text).repr()?.to_string())
}

#[pymethods]
impl PyEvent {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let none = || "None".to_string();
        Ok(match self {
            PyEvent::Enter { phase, depth } => {
                format!("Event.Enter(phase={}, depth={depth})", quoted(py, phase)?)
            }
            PyEvent::Leave {
                phase,
                depth,
                took_s,
                note,
            } => format!(
                "Event.Leave(phase={}, depth={depth}, took_s={took_s}, note={})",
                quoted(py, phase)?,
                match note {
                    Some(note) => quoted(py, note)?,
                    None => none(),
                }
            ),
            PyEvent::Message { level, depth, text } => format!(
                "Event.Message(level={}, depth={depth}, text={})",
                quoted(py, level)?,
                quoted(py, text)?
            ),
            PyEvent::Status { text } => format!("Event.Status(text={})", quoted(py, text)?),
            PyEvent::Count { done, total, unit } => format!(
                "Event.Count(done={done}, total={}, unit={})",
                total.map_or_else(none, |total| total.to_string()),
                quoted(py, unit)?
            ),
            PyEvent::Fraction { of_whole } => format!("Event.Fraction(of_whole={of_whole})"),
            PyEvent::Value { name, value } => {
                format!("Event.Value(name={}, value={value})", quoted(py, name)?)
            }
        })
    }
}
