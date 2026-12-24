// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for running an op of `sfmtool-ops` by its id, and for what
//! a caller asks about one: the registry's ids, an op's description, its help
//! and its settings in the text form. Everything goes through
//! [`DynOp`], so no op is named here and an op added to the registry needs no
//! code in this file. See `specs/ops.md`.

use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{
    registry, DynOp, ObjectType, ObjectValue, OpContext, OpError, OpReads, OpText, OutputValue,
    PhotographScope, Port, ReconstructionOutput,
};
use sfmtool_params::serde_json::json;
use sfmtool_params::ParamPath;

use crate::helpers::{kernel_err, py_to_json, serde_to_py, value_err};
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::{PyEditedReconstruction, PyPointMap};

/// An op's refusal or failure as Python raises it: a param's refusal without
/// [`OpError`]'s "bad params:", and any other error as [`kernel_err`] raises a
/// kernel's.
pub(crate) fn op_err(e: OpError) -> PyErr {
    match e {
        OpError::Params(e) => value_err(e),
        e => kernel_err(e),
    }
}

/// The registered op `op_id` names, or a `ValueError` that lists the ids.
fn find(op_id: &str) -> PyResult<&'static dyn DynOp> {
    registry::op(op_id).ok_or_else(|| {
        let ids: Vec<&str> = registry::OPS.iter().map(|op| op.id()).collect();
        value_err(format!(
            "unknown op {op_id:?}; the ops are {}",
            ids.join(", ")
        ))
    })
}

/// Refuses an op that needs more than one reconstruction and nothing else,
/// from its ports and what it reads.
fn refuse_unless_runnable(op: &dyn DynOp) -> PyResult<()> {
    let one_reconstruction =
        |ports: &[Port]| matches!(ports, [port] if port.object_type == ObjectType::Reconstruction);
    let reads = op.reads();
    if one_reconstruction(op.inputs()) && one_reconstruction(op.outputs()) && reads == OpReads::NONE
    {
        return Ok(());
    }
    let inputs: Vec<String> = op
        .inputs()
        .iter()
        .map(|port| format!("a {}", port.object_type))
        .collect();
    let photographs = match reads.photographs {
        Some(_) => " and reads the photographs",
        None => "",
    };
    Err(value_err(format!(
        "the op {} takes {}{photographs}, and sfmtool.ops.run passes an op one reconstruction and \
         nothing else; use the function of sfmtool.bench that does the same, which takes them",
        op.id(),
        inputs.join(" and "),
    )))
}

/// What :func:`run` gives: the reconstruction, and what the op did.
///
/// - ``reconstruction``: the resulting
///   :class:`~sfmtool.reconstruction.EditedReconstruction`. Where the run
///   changed nothing it is the value the run was given, its pending edits
///   included, as an object of its own.
/// - ``changed``: whether ``reconstruction`` is a next version.
/// - ``map``: the :class:`~sfmtool.reconstruction.PointMap` from an index of
///   the input, as it was given, to the index by which ``values`` names the
///   point; where ``changed``, that is also its index in ``reconstruction``.
///   Where not ``changed`` and ``values`` names no point, it leads every index
///   to itself, a deleted point's too.
/// - ``values``: what the op measured, a dict.
/// - ``outcome``: what the run did, a sentence that starts in lower case and
///   has no full stop.
///
/// :meth:`label` gives the label of the version the run made.
#[pyclass(name = "OpRun", module = "sfmtool.ops", frozen)]
pub struct PyOpRun {
    #[pyo3(get)]
    reconstruction: Py<PyEditedReconstruction>,
    #[pyo3(get)]
    changed: bool,
    #[pyo3(get)]
    map: Py<PyPointMap>,
    #[pyo3(get)]
    values: Py<PyAny>,
    text: OpText,
}

#[pymethods]
impl PyOpRun {
    #[getter]
    fn outcome(&self) -> &str {
        &self.text.outcome
    }

    /// The label of the version the run made, with ``name``, the name of what
    /// it ran on, in its place: ``"Pruned covered observations in bull"``.
    fn label(&self, name: &str) -> String {
        self.text.label.with_name(name)
    }

    fn __repr__(&self) -> String {
        format!(
            "OpRun(changed={}, outcome={:?})",
            if self.changed { "True" } else { "False" },
            self.text.outcome
        )
    }
}

/// Run the op ``op_id`` on ``reconstruction`` and give back what it did, an
/// :class:`OpRun`.
///
/// ``OPS`` lists the ids, and :func:`op_help` gives what an op does and its
/// settings. ``reconstruction`` is an
/// :class:`~sfmtool.reconstruction.EditedReconstruction`, whose base is
/// shared and not copied, and which is not changed. ``params`` is the op's
/// settings as a dict; one left out, or ``params`` left out, is the default.
///
/// It runs an op that takes one reconstruction, writes its next version and
/// reads no photograph. ``progress``, a :class:`sfmtool.progress.Progress`,
/// receives what the op reports, and cancelling it stops the run. The run
/// goes with the GIL released, while the calling thread takes the GIL every
/// 50 ms to run Python's signal handlers and deliver the events; a handler
/// that raises (``KeyboardInterrupt`` for Ctrl+C), or an ``on_event`` that
/// raises, stops the run, and its exception is raised.
///
/// Raises ``ValueError`` for an id that names no op, listing the ids; for an
/// op that needs a track or the photographs, saying so; for a setting the op
/// does not have, or a value of the wrong type or out of its range, named by
/// its path (``params.ratio``), and settings the op refuses, before anything
/// is worked on; and for a reconstruction the op refuses. Raises
/// ``TypeError`` for a value in ``params`` that has no JSON form,
/// ``InterruptedError`` where ``progress`` was cancelled, and the exception a
/// signal handler or ``on_event`` raised.
#[pyfunction(name = "run")]
#[pyo3(signature = (op_id, reconstruction, params = None, *, progress = None))]
fn run_op(
    py: Python<'_>,
    op_id: &str,
    reconstruction: &Bound<'_, PyEditedReconstruction>,
    params: Option<&Bound<'_, PyAny>>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<PyOpRun> {
    let op = find(op_id)?;
    refuse_unless_runnable(op)?;
    let params = match params {
        None => json!({}),
        Some(params) => py_to_json(params, "params")?,
    };
    let at = ParamPath::root().key("params");
    op.check_params(&params).map_err(|e| op_err(e.under(&at)))?;
    // A clone shares the base, and the object is not borrowed while the run
    // goes.
    let input = Arc::new(reconstruction.try_borrow()?.inner.clone());
    let inputs = [ObjectValue::from_arc(Arc::clone(&input))];
    let done = run(py, progress.as_deref(), Watch::Polled, |progress| {
        op.run(&inputs, &params, &OpContext::new(), progress)
    })?
    .map_err(|e| op_err(e.under(&at)))?;
    let Some(OutputValue::Reconstruction(output)) = done.outputs.into_iter().next() else {
        return Err(PyRuntimeError::new_err(format!(
            "the op {op_id} wrote no reconstruction, which its ports declare"
        )));
    };
    let (next, changed, map): (Arc<EditedReconstruction>, _, _) = match output {
        ReconstructionOutput::Unchanged { map } => (input, false, map),
        ReconstructionOutput::Next {
            reconstruction,
            map,
        } => (reconstruction, true, map),
    };
    Ok(PyOpRun {
        reconstruction: Py::new(
            py,
            PyEditedReconstruction {
                inner: Arc::unwrap_or_clone(next),
            },
        )?,
        changed,
        map: Py::new(py, PyPointMap::wrap(map))?,
        values: serde_to_py(py, &done.values)?,
        text: done.text,
    })
}

/// What the op ``op_id`` is, as a dict:
///
/// - ``id``, ``title`` and ``doc``, what it does;
/// - ``inputs``: the objects it takes, a list of dicts with ``name``,
///   ``type`` (``"reconstruction"`` or ``"track"``) and ``doc``;
/// - ``reads``: what a run reads besides them, a dict that is empty for an op
///   that reads nothing. ``photographs`` is ``"observed"``, those of the
///   images the input observes, or ``"all"``;
/// - ``defaults``: every setting at its default, as :func:`run` takes
///   ``params``, in the order :func:`op_help` lists them.
///
/// Raises ``ValueError`` listing the ids for an id that names no op.
#[pyfunction]
fn op_info(py: Python<'_>, op_id: &str) -> PyResult<Py<PyAny>> {
    let op = find(op_id)?;
    let meta = op.meta();
    let reads = PyDict::new(py);
    if let Some(scope) = op.reads().photographs {
        reads.set_item(
            "photographs",
            match scope {
                PhotographScope::Observed => "observed",
                PhotographScope::All => "all",
            },
        )?;
    }
    let inputs = op
        .inputs()
        .iter()
        .map(|port| {
            let d = PyDict::new(py);
            d.set_item("name", port.name)?;
            d.set_item("type", port.object_type.name())?;
            d.set_item("doc", port.doc)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let info = PyDict::new(py);
    info.set_item("id", op.id())?;
    info.set_item("title", meta.title)?;
    info.set_item("doc", meta.doc)?;
    info.set_item("inputs", inputs)?;
    info.set_item("reads", reads)?;
    info.set_item(
        "defaults",
        serde_to_py(py, &op.params_schema().default_value())?,
    )?;
    Ok(info.into_any().unbind())
}

/// The text of [`op_help`] for `op`.
pub(crate) fn help_text(op: &dyn DynOp) -> String {
    let meta = op.meta();
    let good_for = match meta.good_for {
        "" => String::new(),
        text => format!("Good for: {text}\n\n"),
    };
    format!(
        "{}: {}\n{}\n\n{good_for}{}",
        op.id(),
        meta.title,
        meta.doc,
        op.params_schema().describe_text()
    )
}

/// What the op ``op_id`` does and its settings, as text for a person: its id
/// and title, what it does, what it is good for where other ops do the same
/// job, then one entry per setting, ``KEY=DEFAULT``, with what the setting
/// takes, its unit, its range and what it is. The keys are the ones
/// :func:`parse_op_text` reads.
///
/// Raises ``ValueError`` listing the ids for an id that names no op.
#[pyfunction]
fn op_help(op_id: &str) -> PyResult<String> {
    Ok(help_text(find(op_id)?))
}

/// Read settings of the op ``op_id`` from the text form an ``sfm xform``
/// option takes, ``[KEY=VALUE][,KEY=VALUE]...``, and return them as the
/// ``params`` argument of :func:`run`: the settings the text gives, checked as
/// :func:`run` checks them, and no other.
///
/// ``KEY`` is a setting's name, with a dot after its group. ``specs/params.md``
/// § "The text form" says what a value may be.
///
/// Raises ``ValueError`` listing the ids for an id that names no op, and
/// ``ValueError`` naming the setting for an unknown key (with the keys at its
/// level), a value of the wrong type or out of its range, a key given twice,
/// and settings the op refuses.
#[pyfunction]
fn parse_op_text(py: Python<'_>, op_id: &str, text: &str) -> PyResult<Py<PyAny>> {
    let op = find(op_id)?;
    let params = op
        .params_schema()
        .parse_given_text(text)
        .map_err(value_err)?;
    op.check_params(&params).map_err(op_err)?;
    serde_to_py(py, &params)
}

/// Register `OPS`, `OpRun` and the functions on the `sfmtool.ops` submodule.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOpRun>()?;
    m.add_function(wrap_pyfunction!(run_op, m)?)?;
    m.add_function(wrap_pyfunction!(op_info, m)?)?;
    m.add_function(wrap_pyfunction!(op_help, m)?)?;
    m.add_function(wrap_pyfunction!(parse_op_text, m)?)?;
    let ids = registry::OPS.iter().map(|op| op.id());
    m.add("OPS", PyTuple::new(m.py(), ids)?)?;
    Ok(())
}
