// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Python binding of the whole `Progress`: `sfmtool.progress`.
//!
//! A Python `Progress` stands for a Rust `Progress` it cannot hold, since the
//! Rust type borrows its sink and its cancel flag. It holds instead an
//! `Arc<Shared>` that owns them (the operation's collector, its handler and
//! its cancel flag) and the position of this child in the operation, and
//! builds a Rust `Progress` borrowing from that `Arc` for the length of each
//! call. Every method that reports or makes a child does so through the Rust
//! method of the same name, so the range arithmetic, the depths and the inert
//! detail phase are the Rust type's.
//!
//! A binding takes `progress: Option<PyRef<'_, PyProgress>>` and runs its
//! core call through [`run`](fn@run), which delivers the events to Python's handler
//! on the calling thread and runs Python's signal handlers while the call
//! goes. See `specs/python-progress.md`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::exceptions::{PyInterruptedError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use sfmtool_core::progress::{Cancelled, Event, OpenPhase, Position, Progress};

mod collected;
mod event;
mod kernel_err_cases;
mod replay;
mod run;

use collected::{Kept, PyCollected, PyCount, PyLoggedPhase, PyStageCount};
use event::{parse_level, PyEvent};
pub(crate) use run::{cancelled_err, run, Watch};

/// Take a lock, poisoned or not: what it guards is a reading of an
/// operation's progress, which a panic part-way through one event leaves
/// stale at worst.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What every child of one top `Progress` shares: the cancel flag, the
/// collector and the handler the top was made with.
struct Shared {
    cancel: AtomicBool,
    kept: Mutex<Kept>,
    handler: Option<Py<PyAny>>,
}

impl Shared {
    fn record(&self, event: Event<'_>) {
        lock(&self.kept).record(event);
    }
}

/// An operation's cancel flag, owned: what a task that outlives the binding
/// call that spawned it holds, where a Rust `Progress`, which borrows its
/// flag, cannot go. It keeps the operation's shared state alive, so the task
/// drops it before it says it has finished, and the binding's own `Progress`
/// is what releases that state.
#[derive(Clone)]
pub(crate) struct HeldCancel(Arc<Shared>);

impl HeldCancel {
    /// The flag, set when the operation is cancelled.
    pub(crate) fn flag(&self) -> &AtomicBool {
        &self.0.cancel
    }
}

/// Where a child's events go.
#[derive(Clone)]
enum Route {
    /// To the operation's sink: recorded in its collector, and delivered to
    /// its handler when it has one.
    Top,
    /// Nowhere: a `silenced` child, which keeps only the cancel flag.
    Silenced,
    /// To a tap's handler only, in place of the operation's sink, as Rust's
    /// `tapped` does: the tap passes on what it chooses with `forward`.
    Tapped(Arc<Py<PyAny>>),
}

/// Where a `Progress` stands, which for a `Phase` is known only once it is
/// open.
enum At {
    Fixed(Position),
    Phase(PhaseState),
}

/// A `Phase`'s name, where it was opened from, and whether it is open.
struct PhaseState {
    name: String,
    /// The position of the `Progress` it was made from, which its `Enter`
    /// and `Leave` are reported at.
    parent: Position,
    /// Whether it records only with detail on, as a `detail_phase`.
    detail_only: bool,
    stage: Mutex<Stage>,
}

enum Stage {
    /// Made, and not yet entered.
    Waiting,
    Open(OpenPhase),
    /// Left or abandoned.
    Closed,
}

/// What a long computation tells its caller, and how it is told to stop.
///
/// ``Progress(on_event=None, *, detailed=False)`` makes the top of an
/// operation: its own collector, its own cancel flag, and detailed phases
/// recorded when ``detailed`` is true. Pass it, or a child of it, to any
/// binding that takes ``progress``. ``on_event``, when given, is called with
/// every ``Event`` the operation reports, in the order reported: the events
/// of one binding call on the thread that made the call, and the events
/// Python code reports on the thread that reports them. An exception it
/// raises during a binding call cancels the call and is raised from it.
///
/// The methods report as the Rust ``Progress``'s methods of the same names
/// do (``phase``, ``detail_phase``, ``message``, ``set_status_message``,
/// ``count``, ``set_fraction``, ``value``, ``wants``), make children as they
/// do (``split``, ``split_evenly``, ``silenced``, ``tapped``, ``forward``,
/// ``detailed``), and cancel (``cancel``, ``is_cancelled``,
/// ``check_cancel``). A child shares its top's handler, cancel flag and
/// collector. ``collected()`` reads what the collector has kept, from any
/// thread at any time.
///
/// A cancelled ``Progress`` stays cancelled: a binding given it, or a child
/// of it, raises ``InterruptedError`` without running.
#[pyclass(name = "Progress", module = "sfmtool.progress", subclass, frozen)]
pub(crate) struct PyProgress {
    shared: Arc<Shared>,
    route: Route,
    detail: bool,
    at: At,
}

impl PyProgress {
    /// Where this `Progress` reports, `RuntimeError` for a `Phase` that is not
    /// open.
    fn position(&self) -> PyResult<Position> {
        match &self.at {
            At::Fixed(position) => Ok(*position),
            At::Phase(phase) => match &*lock(&phase.stage) {
                Stage::Open(open) => Ok(open.position()),
                Stage::Waiting => Err(PyRuntimeError::new_err(format!(
                    "the phase {:?} is not open: report through it inside its `with` block",
                    phase.name
                ))),
                Stage::Closed => Err(PyRuntimeError::new_err(format!(
                    "the phase {:?} has closed",
                    phase.name
                ))),
            },
        }
    }

    /// The function this `Progress`'s events are delivered to, if any.
    fn handler(&self) -> Option<&Py<PyAny>> {
        match &self.route {
            Route::Top => self.shared.handler.as_ref(),
            Route::Silenced => None,
            Route::Tapped(handler) => Some(handler),
        }
    }

    /// Whether this `Progress`'s events are recorded in the collector.
    fn records(&self) -> bool {
        matches!(self.route, Route::Top)
    }

    /// Whether this `Progress` reports at all: false for a `silenced` one,
    /// whose Rust `Progress` has no sink.
    fn reports(&self) -> bool {
        !matches!(self.route, Route::Silenced)
    }

    /// The cancel flag every child of the operation shares.
    fn cancel_flag(&self) -> &AtomicBool {
        &self.shared.cancel
    }

    /// The Rust `Progress` this one stands for at `position`, reporting to
    /// `sink`.
    fn build<'s>(
        &'s self,
        sink: &'s (dyn Fn(Event<'_>) + Sync),
        position: Position,
    ) -> Progress<'s> {
        let progress = Progress::to(sink)
            .cancelled_by(&self.shared.cancel)
            .detailed(self.detail)
            .at(position);
        match self.route {
            Route::Silenced => progress.silenced(),
            Route::Top | Route::Tapped(_) => progress,
        }
    }

    /// Record an event in the collector when this `Progress` records.
    fn record(&self, event: Event<'_>) {
        if self.records() {
            self.shared.record(event);
        }
    }

    /// Run `f` under the Rust `Progress` this one stands for at `position`,
    /// recording what it reports and keeping, for [`Self::deliver`], what the
    /// handler is owed. The handler is not called here, so that `f` may run
    /// under a lock the handler could want.
    fn emit<R>(&self, position: Position, f: impl FnOnce(&Progress<'_>) -> R) -> (R, Vec<PyEvent>) {
        let owed = Mutex::new(Vec::new());
        let delivers = self.handler().is_some();
        let sink = |event: Event<'_>| {
            self.record(event);
            if delivers {
                lock(&owed).push(PyEvent::from(event));
            }
        };
        let result = f(&self.build(&sink, position));
        let owed = owed.into_inner().unwrap_or_else(|p| p.into_inner());
        (result, owed)
    }

    /// Call the handler with `events`, in order, on this thread, raising what
    /// it raises.
    fn deliver(&self, py: Python<'_>, events: Vec<PyEvent>) -> PyResult<()> {
        if let Some(handler) = self.handler() {
            for event in events {
                handler.call1(py, (event,))?;
            }
        }
        Ok(())
    }

    /// Report through the Rust `Progress` this one stands for, and deliver
    /// what it reported.
    fn report<R>(&self, py: Python<'_>, f: impl FnOnce(&Progress<'_>) -> R) -> PyResult<R> {
        let (result, owed) = self.emit(self.position()?, f);
        self.deliver(py, owed)?;
        Ok(result)
    }

    /// A child standing where `progress` stands, with its detail setting,
    /// whose events take `route`.
    fn child(&self, progress: &Progress<'_>, route: Route) -> PyProgress {
        PyProgress {
            shared: Arc::clone(&self.shared),
            route,
            detail: progress.is_detailed(),
            at: At::Fixed(progress.position()),
        }
    }

    /// Make `f`'s child of the Rust `Progress` this one stands for. Making a
    /// child reports nothing.
    fn make_child(
        &self,
        route: Route,
        f: impl for<'p> FnOnce(&Progress<'p>) -> Progress<'p>,
    ) -> PyResult<PyProgress> {
        let position = self.position()?;
        let (child, _) = self.emit(position, |progress| self.child(&f(progress), route));
        Ok(child)
    }

    /// The `Phase` named `name`, made from this `Progress` and not yet open.
    fn phase_of(&self, py: Python<'_>, name: String, detail_only: bool) -> PyResult<Py<PyPhase>> {
        let base = PyProgress {
            shared: Arc::clone(&self.shared),
            route: self.route.clone(),
            detail: self.detail,
            at: At::Phase(PhaseState {
                name,
                parent: self.position()?,
                detail_only,
                stage: Mutex::new(Stage::Waiting),
            }),
        };
        Py::new(py, PyClassInitializer::from(base).add_subclass(PyPhase))
    }

    /// The top of an operation of its own: its own collector and cancel
    /// flag, and `handler` called with its events, as `Progress(on_event,
    /// detailed=...)` makes from Python. A binding that holds a cancel flag
    /// across calls makes one when its caller passes no `Progress`.
    pub(crate) fn top(handler: Option<Py<PyAny>>, detailed: bool) -> PyProgress {
        PyProgress {
            shared: Arc::new(Shared {
                cancel: AtomicBool::new(false),
                kept: Mutex::new(Kept::new()),
                handler,
            }),
            route: Route::Top,
            detail: detailed,
            at: At::Fixed(Progress::none().position()),
        }
    }

    /// The operation's cancel flag, in a form a task that outlives the
    /// binding call, such as a rayon task a binding spawns, can own.
    pub(crate) fn held_cancel(&self) -> HeldCancel {
        HeldCancel(Arc::clone(&self.shared))
    }

    /// `InterruptedError` when the operation has been cancelled.
    fn refuse_if_cancelled(&self) -> PyResult<()> {
        if self.cancel_flag().load(Ordering::Relaxed) {
            Err(PyInterruptedError::new_err(Cancelled.to_string()))
        } else {
            Ok(())
        }
    }
}

#[pymethods]
impl PyProgress {
    #[new]
    #[pyo3(signature = (on_event=None, *, detailed=false))]
    fn new(on_event: Option<Bound<'_, PyAny>>, detailed: bool) -> PyResult<Self> {
        if let Some(handler) = &on_event {
            if !handler.is_callable() {
                return Err(PyTypeError::new_err(format!(
                    "on_event must be callable or None, not {}",
                    handler.get_type().name()?
                )));
            }
        }
        Ok(PyProgress::top(on_event.map(Bound::unbind), detailed))
    }

    /// A phase named ``name``, one depth deeper over the same range: a
    /// ``Phase``, which reports its ``Enter`` when its ``with`` block is
    /// entered and its ``Leave`` when the block is left.
    fn phase(&self, py: Python<'_>, name: String) -> PyResult<Py<PyPhase>> {
        self.phase_of(py, name, false)
    }

    /// The same, recorded only when detail is on, and inert otherwise: no
    /// event, and whatever runs inside reports at this depth.
    fn detail_phase(&self, py: Python<'_>, name: String) -> PyResult<Py<PyPhase>> {
        self.phase_of(py, name, true)
    }

    /// Append a message, at level ``"info"`` or ``"warn"``.
    fn message(&self, py: Python<'_>, level: &str, text: &str) -> PyResult<()> {
        let level = parse_level(level)?;
        self.report(py, |progress| {
            progress.message(level, format_args!("{text}"))
        })
    }

    /// Replace the one-line statement of what the operation is doing now.
    fn set_status_message(&self, py: Python<'_>, text: &str) -> PyResult<()> {
        self.report(py, |progress| {
            progress.set_status_message(format_args!("{text}"))
        })
    }

    /// How far along, in this call's own unit. A known, non-zero ``total``
    /// also reports the fraction ``done / total`` within this call's range.
    #[pyo3(signature = (done, total, unit))]
    fn count(&self, py: Python<'_>, done: u64, total: Option<u64>, unit: &str) -> PyResult<()> {
        self.report(py, |progress| progress.count(done, total, unit))
    }

    /// Where this call has got to within its own range, clamped into
    /// ``0.0..=1.0`` (a NaN reads as ``0.0``) and mapped into the whole
    /// operation's.
    fn set_fraction(&self, py: Python<'_>, f: f32) -> PyResult<()> {
        self.report(py, |progress| progress.set_fraction(f))
    }

    /// Report a number this call reached, under ``name``.
    fn value(&self, py: Python<'_>, name: &str, value: f64) -> PyResult<()> {
        self.report(py, |progress| progress.value(name, value))
    }

    /// Whether anything listens at ``level`` (``"info"`` or ``"warn"``): false
    /// only for a ``silenced`` child.
    fn wants(&self, level: &str) -> PyResult<bool> {
        let level = parse_level(level)?;
        let position = self.position()?;
        Ok(self.emit(position, |progress| progress.wants(level)).0)
    }

    /// This call's range carved into one piece per weight, in proportion to
    /// the weights, which are relative; a weight that is negative, zero or
    /// not finite counts as zero, and with nothing positive the range is
    /// split evenly.
    fn split(&self, weights: Vec<f32>) -> PyResult<Vec<PyProgress>> {
        let position = self.position()?;
        let (children, _) = self.emit(position, |progress| {
            progress
                .split_weights(&weights)
                .iter()
                .map(|piece| self.child(piece, self.route.clone()))
                .collect()
        });
        Ok(children)
    }

    /// ``n`` equal pieces of this call's range.
    fn split_evenly<'py>(&self, py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyList>> {
        let position = self.position()?;
        let noop = |_: Event<'_>| {};
        let progress = self.build(&noop, position);
        let pieces = PyList::empty(py);
        for piece in progress.split_evenly(n) {
            pieces.append(self.child(&piece, self.route.clone()))?;
        }
        Ok(pieces)
    }

    /// A child that reports nothing, with detail off, and is cancelled when
    /// this one is.
    fn silenced(&self) -> PyResult<PyProgress> {
        self.make_child(Route::Silenced, |progress| progress.silenced())
    }

    /// The same ``Progress``, at the same depth, over the same range, with
    /// the same detail setting and cancel flag, whose events go to
    /// ``on_event`` instead of to this one's sink. ``on_event`` passes on
    /// what it chooses with ``forward`` on this ``Progress``.
    fn tapped(&self, on_event: Bound<'_, PyAny>) -> PyResult<PyProgress> {
        if !on_event.is_callable() {
            return Err(PyTypeError::new_err(format!(
                "on_event must be callable, not {}",
                on_event.get_type().name()?
            )));
        }
        let tap = Route::Tapped(Arc::new(on_event.unbind()));
        self.make_child(tap, |progress| *progress)
    }

    /// Send ``event`` to this ``Progress``'s sink as it is, depth and
    /// fraction included: what a tap calls to pass on an event it read.
    fn forward(&self, py: Python<'_>, event: PyRef<'_, PyEvent>) -> PyResult<()> {
        let position = self.position()?;
        let owed =
            event.with_rust(|event| self.emit(position, |progress| progress.forward(event)).1)?;
        self.deliver(py, owed)
    }

    /// The same ``Progress`` with detailed phases recorded, or not.
    fn detailed(&self, on: bool) -> PyResult<PyProgress> {
        self.make_child(self.route.clone(), |progress| progress.detailed(on))
    }

    /// Whether detailed phases are recorded.
    #[getter]
    fn is_detailed(&self) -> bool {
        self.detail
    }

    /// Set the operation's cancel flag, from any thread: every binding
    /// running under this ``Progress`` or any child of it stops at its next
    /// check and raises ``InterruptedError``. The flag stays set.
    fn cancel(&self) {
        self.cancel_flag().store(true, Ordering::Relaxed);
    }

    /// Whether the operation's cancel flag is set.
    #[getter]
    fn is_cancelled(&self) -> bool {
        self.cancel_flag().load(Ordering::Relaxed)
    }

    /// Raise ``InterruptedError`` when the operation's cancel flag is set.
    fn check_cancel(&self) -> PyResult<()> {
        self.refuse_if_cancelled()
    }

    /// What the operation's collector has kept, copied in one step: a
    /// ``Collected``.
    fn collected(&self) -> PyCollected {
        lock(&self.shared.kept).collected()
    }
}

/// An open phase, and the ``Progress`` for whatever runs inside it: a
/// context manager and a subclass of ``Progress``, made by
/// ``Progress.phase`` or ``detail_phase``.
///
/// Entering its ``with`` block reports its ``Enter``; leaving the block
/// reports its ``Leave``, with the time between the two and its note, whether
/// the block ended normally or by an exception. Inside the block it is a
/// ``Progress`` one depth deeper over its parent's range (at its parent's
/// depth when it is not recording), to report through or to pass to a
/// binding; outside it, reporting through it raises ``RuntimeError``. A phase
/// is entered once.
#[pyclass(name = "Phase", module = "sfmtool.progress", extends = PyProgress, frozen)]
pub(crate) struct PyPhase;

impl PyPhase {
    /// The base `Progress` and the phase's state.
    fn parts<'a>(slf: &'a Bound<'_, Self>) -> (&'a PyProgress, &'a PhaseState) {
        let base = slf.as_super().get();
        match &base.at {
            At::Phase(phase) => (base, phase),
            At::Fixed(_) => unreachable!("a Phase is always made with its phase state"),
        }
    }

    /// Close the open phase with `close`, reporting what it reports,
    /// `RuntimeError` when the phase is not open.
    fn close(
        slf: &Bound<'_, Self>,
        close: impl FnOnce(OpenPhase, &Progress<'_>, &str),
    ) -> PyResult<()> {
        let (base, phase) = Self::parts(slf);
        let owed = {
            let mut stage = lock(&phase.stage);
            let open = match std::mem::replace(&mut *stage, Stage::Closed) {
                Stage::Open(open) => open,
                Stage::Waiting => {
                    *stage = Stage::Waiting;
                    return Err(PyRuntimeError::new_err(format!(
                        "the phase {:?} was never entered",
                        phase.name
                    )));
                }
                Stage::Closed => {
                    return Err(PyRuntimeError::new_err(format!(
                        "the phase {:?} has closed already",
                        phase.name
                    )))
                }
            };
            base.emit(phase.parent, |progress| close(open, progress, &phase.name))
                .1
        };
        base.deliver(slf.py(), owed)
    }
}

#[pymethods]
impl PyPhase {
    fn __enter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        let (base, phase) = Self::parts(slf);
        let owed = {
            let mut stage = lock(&phase.stage);
            if !matches!(*stage, Stage::Waiting) {
                return Err(PyRuntimeError::new_err(format!(
                    "the phase {:?} has been entered already: a phase is entered once",
                    phase.name
                )));
            }
            let (open, owed) = base.emit(phase.parent, |progress| {
                if phase.detail_only {
                    progress.enter_detail(&phase.name)
                } else {
                    progress.enter(&phase.name)
                }
            });
            *stage = Stage::Open(open);
            owed
        };
        base.deliver(slf.py(), owed)?;
        Ok(slf.clone())
    }

    /// Report the ``Leave``; an exception leaving the block is not
    /// suppressed.
    #[pyo3(signature = (*_exc_info))]
    fn __exit__(slf: &Bound<'_, Self>, _exc_info: &Bound<'_, PyTuple>) -> PyResult<bool> {
        Self::close(slf, |open, progress, name| open.leave(progress, name))?;
        Ok(false)
    }

    /// Say what this phase did, for its ``Leave``: ``"reused"``,
    /// ``"46 231 points"``. Replaces what it was last told.
    fn note(slf: &Bound<'_, Self>, text: &str) -> PyResult<()> {
        let (_, phase) = Self::parts(slf);
        match &mut *lock(&phase.stage) {
            Stage::Open(open) => {
                open.note(format_args!("{text}"));
                Ok(())
            }
            Stage::Waiting | Stage::Closed => Err(PyRuntimeError::new_err(format!(
                "the phase {:?} is not open",
                phase.name
            ))),
        }
    }

    /// Close the phase without a ``Leave``: it did not run. Its ``Enter``
    /// has been reported, so a collector treats it as abandoned. Leaving the
    /// ``with`` block afterwards raises ``RuntimeError``.
    fn abandon(slf: &Bound<'_, Self>) -> PyResult<()> {
        // Dropping an `OpenPhase` without leaving it is what abandons it.
        Self::close(slf, |_abandoned, _, _| {})
    }

    /// Whether this phase records anything: false for a ``detail_phase``
    /// with detail off and for a phase of a ``silenced`` ``Progress``.
    #[getter]
    fn is_recording(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let (_, phase) = Self::parts(slf);
        match &*lock(&phase.stage) {
            Stage::Open(open) => Ok(open.is_recording()),
            Stage::Waiting | Stage::Closed => Err(PyRuntimeError::new_err(format!(
                "the phase {:?} is not open",
                phase.name
            ))),
        }
    }
}

/// Register `Progress`, `Phase`, `Event`, `Collected`, `Count`,
/// `StageCount`, `LoggedPhase` and the test-support `_replay` and
/// `_kernel_err_cases` on the `sfmtool.progress` submodule.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProgress>()?;
    m.add_class::<PyPhase>()?;
    m.add_class::<PyEvent>()?;
    m.add_class::<PyCollected>()?;
    m.add_class::<PyCount>()?;
    m.add_class::<PyStageCount>()?;
    m.add_class::<PyLoggedPhase>()?;
    m.add_function(wrap_pyfunction!(replay::replay, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_err_cases::kernel_err_cases, m)?)?;
    Ok(())
}
