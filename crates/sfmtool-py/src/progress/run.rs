// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`run`]: how a binding runs its core call under a Python `Progress`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyInterruptedError;
use pyo3::prelude::*;

use sfmtool_core::camera::report_photograph_reads;
use sfmtool_core::progress::{Cancelled, Event, Progress};

use super::event::PyEvent;
use super::{lock, PyProgress};

/// How long the calling thread waits for events before it runs Python's
/// signal handlers again, when the call runs on a thread of its own.
const PATIENCE: Duration = Duration::from_millis(50);

/// When a binding's call runs Python's signal handlers, so that Ctrl+C
/// stops it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Watch {
    /// At each event the call reports from the calling thread, and not
    /// otherwise. The call runs on the calling thread, unless the `Progress`
    /// has a handler to deliver to.
    AtEvents,
    /// Every 50 ms, from the calling thread, while the call runs on a scoped
    /// thread of its own: for a call whose work runs on the rayon pool,
    /// whose workers cannot run the handlers.
    Polled,
}

/// Run `call` with the GIL released, under a Rust `Progress` built from
/// `progress` (its sink, its cancel flag, its position and its detail), or,
/// for `None`, under one with a cancel flag of its own.
///
/// Under a detailed `Progress` the call's reads of photographs are summed
/// and reported when it returns
/// ([`sfmtool_core::camera::report_photograph_reads`]): `photograph reads`
/// and `photograph cache`, as phases that have already run, after a message
/// saying what they are. A call that reads no photograph reports neither.
///
/// The call runs on a scoped thread of its own when `progress` has a handler
/// (`on_event`, or a tapped child's function) or `watch` is
/// [`Watch::Polled`]. The calling thread runs Python's signal handlers once
/// before starting it, and then waits for the call's events,
/// waking when they arrive or 50 ms pass, and each time it wakes it takes the
/// GIL once, runs Python's signal handlers, and calls the handler with every
/// event queued, in order. Otherwise the call runs on the calling thread, and
/// its sink runs the signal handlers at each event reported from the calling
/// thread, a silenced `Progress` included: it reports nothing, but its call
/// is watched as one given no `Progress` is. Either way the collector records
/// every event as it arrives, on whatever thread reports it.
///
/// A signal handler or an event handler that raises sets the cancel flag,
/// and its exception is raised once the call has returned, whatever the call
/// returned; after it, no more events are delivered. Otherwise the call's own
/// result is handed back for the binding to raise its errors from. A panic on
/// the call's thread is resumed on the calling thread.
///
/// # Errors
///
/// `RuntimeError` for a `Phase` that is not open, and `InterruptedError`
/// without calling `call` when the operation has been cancelled already; the
/// exception a signal or event handler raised.
pub(crate) fn run<T: Send>(
    py: Python<'_>,
    progress: Option<&PyProgress>,
    watch: Watch,
    call: impl FnOnce(&Progress<'_>) -> T + Send,
) -> PyResult<T> {
    let position = progress.map(PyProgress::position).transpose()?;
    if let Some(progress) = progress {
        progress.refuse_if_cancelled()?;
    }
    let private = AtomicBool::new(false);
    let cancel = progress.map_or(&private, PyProgress::cancel_flag);
    let at = progress.zip(position);
    let handler = progress.and_then(PyProgress::handler);
    // A detailed `Progress` is also told what the call's reads of photographs
    // cost, once, when the call returns.
    let call = |progress: &Progress<'_>| report_photograph_reads(progress, call);
    if handler.is_some() || watch == Watch::Polled {
        on_a_thread_of_its_own(py, at, cancel, handler, call)
    } else {
        on_the_calling_thread(py, at, cancel, call)
    }
}

/// [`run`] for a call that has nothing to deliver while it runs.
fn on_the_calling_thread<T: Send>(
    py: Python<'_>,
    at: Option<(&PyProgress, sfmtool_core::progress::Position)>,
    cancel: &AtomicBool,
    call: impl FnOnce(&Progress<'_>) -> T + Send,
) -> PyResult<T> {
    let calling = std::thread::current().id();
    let raised: Mutex<Option<PyErr>> = Mutex::new(None);
    let sink = |event: Event<'_>| {
        if let Some((progress, _)) = at {
            progress.record(event);
        }
        // CPython runs signal handlers only on the main thread, so an event
        // from a rayon worker would take the GIL and run none.
        if std::thread::current().id() == calling && !cancel.load(Ordering::Relaxed) {
            if let Err(e) = Python::attach(|py| py.check_signals()) {
                *lock(&raised) = Some(e);
                cancel.store(true, Ordering::Relaxed);
            }
        }
    };
    // A silenced `Progress` reports nothing, but the signal check is the
    // binding's rather than a report, so its call runs under the sink that
    // checks and keeps nothing, as a call given no `Progress` does, with the
    // operation's cancel flag.
    let result = py.detach(|| match at {
        Some((progress, position)) if progress.reports() => call(&progress.build(&sink, position)),
        _ => call(&Progress::to(&sink).cancelled_by(cancel)),
    });
    let raised = raised.into_inner().unwrap_or_else(|p| p.into_inner());
    finish(raised, result)
}

/// [`run`] for a call with a handler to deliver to, or whose work cannot run
/// the signal handlers itself.
fn on_a_thread_of_its_own<T: Send>(
    py: Python<'_>,
    at: Option<(&PyProgress, sfmtool_core::progress::Position)>,
    cancel: &AtomicBool,
    handler: Option<&Py<PyAny>>,
    call: impl FnOnce(&Progress<'_>) -> T + Send,
) -> PyResult<T> {
    // A signal already pending stops the call before it starts: the loop
    // below first runs the handlers when it wakes, by which time a short
    // call could have finished its work, a save written its file.
    if let Err(e) = py.check_signals() {
        cancel.store(true, Ordering::Relaxed);
        return Err(e);
    }
    let queue = Queue::default();
    let sink = |event: Event<'_>| {
        if let Some((progress, _)) = at {
            progress.record(event);
        }
        if handler.is_some() {
            queue.push(PyEvent::from(event));
        }
    };
    let mut raised: Option<PyErr> = None;
    let joined = py.detach(|| {
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                // Marks the queue finished however the call ends, a panic
                // included, so the loop below ends.
                let _finished = Finished(&queue);
                match at {
                    Some((progress, position)) => call(&progress.build(&sink, position)),
                    None => {
                        let none: Progress<'_> = Progress::none();
                        call(&none.cancelled_by(cancel))
                    }
                }
            });
            loop {
                let (events, finished) = queue.wait(PATIENCE);
                Python::attach(|py| {
                    if raised.is_none() {
                        if let Err(e) = py.check_signals() {
                            raised = Some(e);
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                    let Some(handler) = handler else { return };
                    for event in events {
                        if raised.is_some() {
                            break;
                        }
                        if let Err(e) = handler.call1(py, (event,)) {
                            raised = Some(e);
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                });
                if finished {
                    break;
                }
            }
            worker.join()
        })
    });
    let result = joined.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    finish(raised, result)
}

/// The exception a handler raised, whatever the call returned, or else the
/// call's result. A handler can raise after the call's last check of the
/// flag, so the call ends without being cancelled; its exception is raised
/// all the same, or a Ctrl+C would be lost.
fn finish<T>(raised: Option<PyErr>, result: T) -> PyResult<T> {
    match raised {
        Some(e) => Err(e),
        None => Ok(result),
    }
}

/// The events of one binding call waiting for the calling thread, and
/// whether the call has returned.
#[derive(Default)]
struct Queue {
    queued: Mutex<Queued>,
    ready: Condvar,
}

#[derive(Default)]
struct Queued {
    events: Vec<PyEvent>,
    finished: bool,
}

impl Queue {
    fn push(&self, event: PyEvent) {
        let mut queued = lock(&self.queued);
        let was_empty = queued.events.is_empty();
        queued.events.push(event);
        drop(queued);
        // A waiter sleeps only while the queue is empty.
        if was_empty {
            self.ready.notify_one();
        }
    }

    fn finish(&self) {
        lock(&self.queued).finished = true;
        self.ready.notify_one();
    }

    /// Every event queued, waiting up to `patience` for one when there are
    /// none, and whether the call had returned when they were taken, in
    /// which case they are the last.
    fn wait(&self, patience: Duration) -> (Vec<PyEvent>, bool) {
        let queued = lock(&self.queued);
        let (mut queued, _) = self
            .ready
            .wait_timeout_while(queued, patience, |queued| {
                queued.events.is_empty() && !queued.finished
            })
            .unwrap_or_else(|p| p.into_inner());
        (std::mem::take(&mut queued.events), queued.finished)
    }
}

/// Marks a [`Queue`] finished when dropped.
struct Finished<'q>(&'q Queue);

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// `InterruptedError` for a call that returned [`Cancelled`].
pub(crate) fn cancelled_err(cancelled: Cancelled) -> PyErr {
    PyInterruptedError::new_err(cancelled.to_string())
}
