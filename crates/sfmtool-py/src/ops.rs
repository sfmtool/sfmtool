// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for running an op of `sfmtool-ops` by its id, and for what
//! a caller asks about one: the registry's ids, an op's description, its help
//! and its settings in the text form. Everything goes through
//! [`DynOp`], so no op is named here and an op added to the registry needs no
//! code in this file. What a run reads ([`DynOp::run_reads`]) is prepared in
//! [`photographs`] and [`sift_index`], and [`functions`] makes a Python function of each op that
//! [`run_op`] runs. See `specs/ops.md`.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{
    edits_one_reconstruction, registry, DynOp, ObjectValue, OpContext, OpError, OpText,
    OutputValue, PhotographScope, Photographs, ReconstructionOutput,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, OpChoiceType, ParamPath};

use crate::helpers::{kernel_err, py_to_json, serde_to_py, value_err};
use crate::patches::views::PosedViews;
use crate::photographs::PyPhotographCache;
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::{PyEditedReconstruction, PyPointMap};

mod functions;
mod photographs;
mod sift_index;

create_exception!(
    sfmtool.ops,
    OpRefusedError,
    PyValueError,
    "An op refused what it was asked: a setting, the reconstruction, or a run \
     that would need too much memory. The same call is refused again until one \
     of them changes. A run that fails, as on a photograph that cannot be read, \
     raises another exception."
);

/// An op's error as Python raises it: a refusal ([`OpError::is_refusal`]) is an
/// [`OpRefusedError`], a param's without [`OpError`]'s "bad params:", and any
/// other error is raised as [`kernel_err`] raises a kernel's.
fn op_err(e: OpError) -> PyErr {
    match e {
        OpError::Params(e) => OpRefusedError::new_err(e.to_string()),
        e if e.is_refusal() => OpRefusedError::new_err(e.to_string()),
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

/// Refuses an op that takes anything but one reconstruction, or does not write
/// its next version, from its ports.
fn refuse_unless_runnable(op: &dyn DynOp) -> PyResult<()> {
    if edits_one_reconstruction(op) {
        return Ok(());
    }
    let inputs: Vec<String> = op
        .inputs()
        .iter()
        .map(|port| format!("a {}", port.object_type))
        .collect();
    Err(value_err(format!(
        "the op {} takes {}, and sfmtool.ops.run passes an op one reconstruction; use the \
         function of sfmtool.bench that does the same, which takes them",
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
///   the input, as it was given, to the index of the point in
///   ``reconstruction``. Where not ``changed``, the input stands, so it leads
///   every index to itself, a deleted point's too.
/// - ``values``: what the op measured, a dict. A value with one entry per point,
///   such as ``values["points"]`` of ``refine_all_normals``, is a list of dicts,
///   one per live point of ``reconstruction``, whose ``index`` is the point's
///   index there, in ascending order. The indexes have gaps where the run
///   changed nothing and ``reconstruction`` holds pending point edits.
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
/// It runs an op that takes one reconstruction and writes its next version.
/// Each such op is also a function of this module, named by its id, that takes
/// the settings as keywords: ``prune_covered_observations(edited, ratio=3)``.
///
/// Where the op reads photographs (``op_info(op_id)["reads"]``), the run reads
/// them from the reconstruction's workspace: those of the images its points
/// observe, or of every image, as the op declares. ``cache``, a
/// :class:`~sfmtool.photographs.PhotographCache`, is the cache it reads them
/// through, so that calls share the photographs' tiles and mipmaps; without one
/// the run makes a cache of its own. A caller that holds the photographs
/// already gives ``images`` instead: one decoded image per image of the
/// reconstruction, or an :class:`~sfmtool.patches.ImagePyramidSet`. An op that
/// reads no photograph uses neither.
///
/// Where the op reads the SIFT index and the settings do not switch that off,
/// ``sift_index_file`` is the path of the reconstruction's index file, the
/// ``.kdf`` that :func:`sift_index_path` names for a ``.sfmr`` file. The run
/// opens it and checks that it is an index of the reconstruction's images as
/// they stand, from the ``.sift`` files on disk now. With no path, no file
/// there, or an index that is stale, the op is told so and decides: Expand
/// All Track Views runs on its other source and its ``values`` and
/// ``outcome`` say why. A run that does not read the index opens no file.
///
/// ``progress``, a :class:`sfmtool.progress.Progress`,
/// receives what the run reports, the phase ``decode images`` with its count of
/// ``images`` where it reads files and then the op's own, and cancelling it
/// stops the run. The run
/// goes with the GIL released, while the calling thread takes the GIL every
/// 50 ms to run Python's signal handlers and deliver the events; a handler
/// that raises (``KeyboardInterrupt`` for Ctrl+C), or an ``on_event`` that
/// raises, stops the run, and its exception is raised.
///
/// Raises ``OpRefusedError``, a ``ValueError``, for what the op refuses: a
/// setting it does not have, or a value of the wrong type or out of its range,
/// named by its path (``params.ratio``), other settings it refuses and a
/// reconstruction it refuses, all before any photograph is read; and a run that
/// would need too much memory, which it may know only once the photographs are
/// read. Raises a plain ``ValueError`` for an id that names no op, listing the
/// ids; for an op that needs a track, saying so; for ``images`` and ``cache``
/// together; and for a photograph that is not its camera's size, or ``images``
/// that are not one per image; and ``OSError`` for a ``sift_index_file`` that is
/// no ``.kdf``. Raises ``TypeError`` for a value in ``params``
/// that has no JSON form, ``FileNotFoundError`` for a photograph that does not
/// exist, ``OSError`` for one that cannot be read, ``RuntimeError`` for a
/// workspace file with an invalid ``mipmap_options`` and for a photograph that
/// changed while the op read it, ``InterruptedError`` where ``progress`` was
/// cancelled, and the exception a signal handler or ``on_event`` raised.
#[pyfunction(name = "run")]
#[pyo3(signature = (
    op_id, reconstruction, params = None, *, images = None, cache = None, sift_index_file = None,
    progress = None
))]
#[allow(clippy::too_many_arguments)]
fn run_op(
    py: Python<'_>,
    op_id: &str,
    reconstruction: &Bound<'_, PyEditedReconstruction>,
    params: Option<&Bound<'_, PyAny>>,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<PyRef<'_, PyPhotographCache>>,
    sift_index_file: Option<PathBuf>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<PyOpRun> {
    let op = find(op_id)?;
    refuse_unless_runnable(op)?;
    let params = match params {
        None => json!({}),
        Some(params) => py_to_json(params, "params")?,
    };
    let arguments = RunArguments {
        images,
        cache,
        sift_index_file,
        progress,
    };
    let at = ParamPath::root().key("params");
    run_checked(py, op, reconstruction.clone(), &params, &at, arguments)
}

/// What a run takes besides the reconstruction and the settings, as [`run_op`]
/// describes them.
struct RunArguments<'a, 'py> {
    images: Option<&'a Bound<'py, PyAny>>,
    cache: Option<PyRef<'py, PyPhotographCache>>,
    sift_index_file: Option<PathBuf>,
    progress: Option<PyRef<'py, PyProgress>>,
}

/// Runs `op`, which takes one reconstruction and writes its next version, at
/// the settings `params`, which a refusal names by their paths under `at`.
fn run_checked<'py>(
    py: Python<'py>,
    op: &dyn DynOp,
    reconstruction: Bound<'py, PyEditedReconstruction>,
    params: &Value,
    at: &ParamPath,
    arguments: RunArguments<'_, 'py>,
) -> PyResult<PyOpRun> {
    let RunArguments {
        images,
        cache,
        sift_index_file,
        progress,
    } = arguments;
    op.check_params(params).map_err(|e| op_err(e.under(at)))?;
    // A clone shares the base, and the object is not borrowed while the run
    // goes.
    let input = Arc::new(reconstruction.try_borrow()?.inner.clone());
    let inputs = [ObjectValue::from_arc(Arc::clone(&input))];
    let op_failed = |e: OpError| op_err(e.under(at));
    // What this run reads, which is no more than the op declares and can be
    // less: a resource the settings switch off is not prepared.
    let reads = op.run_reads(params).map_err(op_failed)?;
    let prepare_sift_index = |progress: &sfmtool_core::progress::Progress<'_>| {
        reads
            .sift_index
            .then(|| sift_index::prepare(&input.base, sift_index_file.as_deref(), progress))
            .transpose()
    };
    let done = match reads.photographs {
        None if !reads.sift_index => run(py, progress.as_deref(), Watch::Polled, |progress| {
            op.run(&inputs, params, &OpContext::new(), progress)
                .map_err(op_failed)
        })?,
        None => {
            // Refuse the reconstruction before a file is read.
            op.check(&inputs, params).map_err(op_failed)?;
            run(py, progress.as_deref(), Watch::Polled, |progress| {
                let index = prepare_sift_index(progress)?;
                let mut ctx = OpContext::new();
                if let Some(index) = &index {
                    ctx = ctx.with_sift_index(index.resource());
                }
                op.run(&inputs, params, &ctx, progress).map_err(op_failed)
            })?
        }
        Some(scope) => {
            // Refuse the reconstruction before a photograph is read.
            op.check(&inputs, params).map_err(op_failed)?;
            let posed = PosedViews::from_reconstruction(&input.base);
            let source = photographs::source(&posed, images, cache.as_deref())?;
            run(py, progress.as_deref(), Watch::Polled, |progress| {
                let index = prepare_sift_index(progress)?;
                let read;
                let (sources, progress) = match &source {
                    photographs::Source::Given(given) => (given.as_slice(), *progress),
                    photographs::Source::Files(cache) => {
                        let [reading, running] = progress.split(photographs::READ_AND_RUN);
                        read = photographs::read(&input, &posed, scope, cache, &reading)?;
                        (&read[..], running)
                    }
                };
                let views = posed.views(sources);
                let pool = RegionPool::for_kernel_call();
                let mut ctx = OpContext::new().with_photographs(Photographs {
                    images: &views,
                    pool: &pool,
                });
                if let Some(index) = &index {
                    ctx = ctx.with_sift_index(index.resource());
                }
                op.run(&inputs, params, &ctx, &progress).map_err(op_failed)
            })?
        }
    }?;
    let Some(OutputValue::Reconstruction(output)) = done.outputs.into_iter().next() else {
        return Err(PyRuntimeError::new_err(format!(
            "the op {} wrote no reconstruction, which its ports declare",
            op.id()
        )));
    };
    let map = output.map().clone();
    let (next, changed): (Arc<EditedReconstruction>, _) = match output {
        ReconstructionOutput::Unchanged => (input, false),
        ReconstructionOutput::Next { reconstruction, .. } => (reconstruction, true),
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
/// - ``reads``: what a run at some settings reads besides them, a dict that
///   is empty for an op that reads nothing. ``photographs`` is
///   ``"observed"``, those of the images the input observes, or ``"all"``,
///   and ``sift_index`` is ``True`` for an op that reads the reconstruction's
///   SIFT index. A run whose settings switch a resource off does not read it;
/// - ``defaults``: every setting at its default, as :func:`run` takes
///   ``params``, in the order :func:`op_help` lists them.
///
/// Raises ``ValueError`` listing the ids for an id that names no op.
#[pyfunction]
fn op_info(py: Python<'_>, op_id: &str) -> PyResult<Py<PyAny>> {
    let op = find(op_id)?;
    let meta = op.meta();
    let reads = PyDict::new(py);
    let declared = op.reads();
    if let Some(scope) = declared.photographs {
        reads.set_item(
            "photographs",
            match scope {
                PhotographScope::Observed => "observed",
                PhotographScope::All => "all",
            },
        )?;
    }
    if declared.sift_index {
        reads.set_item("sift_index", true)?;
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
fn help_text(op: &dyn DynOp) -> String {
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

/// The ops the setting ``setting`` of `op` chooses from, or a `ValueError`
/// where it is no setting whose value is an op.
fn choice_of(op: &dyn DynOp, setting: &str) -> PyResult<OpChoiceType> {
    let field = op
        .params_schema()
        .fields
        .into_iter()
        .find(|field| field.name == setting);
    match field.map(|field| field.field_type) {
        Some(FieldType::OpChoice(choice)) => Ok(choice),
        _ => Err(value_err(format!(
            "the op {} has no setting {setting:?} whose value is an op",
            op.id()
        ))),
    }
}

/// What the op ``op_id`` does and its settings, as text for a person: its id
/// and title, what it does, what it is good for where other ops do the same
/// job, then one entry per setting, ``KEY=DEFAULT``, with what the setting
/// takes, its unit, its range and what it is. The keys are the ones
/// :func:`parse_op_text` reads.
///
/// With ``setting``, the name of a setting of the op whose value is an op, it
/// is instead one paragraph per op that setting takes, the default first: its
/// id and what it is good for, so that one can be chosen.
///
/// Raises ``ValueError`` listing the ids for an id that names no op, and for a
/// ``setting`` that is none of the op's or whose value is no op.
#[pyfunction]
#[pyo3(signature = (op_id, setting = None))]
fn op_help(op_id: &str, setting: Option<&str>) -> PyResult<String> {
    let op = find(op_id)?;
    let Some(setting) = setting else {
        return Ok(help_text(op));
    };
    let choice = choice_of(op, setting)?;
    let (default, others): (Vec<_>, Vec<_>) = choice
        .members
        .iter()
        .partition(|member| member.id == choice.default);
    let paragraph = |mark: &str, id: &str, good_for: &str| format!("{id}{mark}: {good_for}");
    let paragraphs: Vec<String> = default
        .iter()
        .map(|member| paragraph(" (the default)", member.id, member.good_for))
        .chain(
            others
                .iter()
                .map(|member| paragraph("", member.id, member.good_for)),
        )
        .collect();
    Ok(paragraphs.join("\n\n"))
}

/// Read settings of the op ``op_id`` from the text form an ``sfm xform``
/// option takes, ``[KEY=VALUE][,KEY=VALUE]...``, and return them as the
/// ``params`` argument of :func:`run`: the settings the text gives, checked as
/// :func:`run` checks them, and no other.
///
/// ``KEY`` is a setting's name, with a dot after its group. ``specs/params.md``
/// § "The text form" says what a value may be.
///
/// With ``setting``, the name of a setting of the op whose value is an op, the
/// text is that setting's value alone, ``[OP][,KEY=VALUE]...``: an op it takes,
/// or none for the default, and that op's settings. A refusal then names a
/// ``KEY`` as the text writes it.
///
/// Raises ``ValueError`` listing the ids for an id that names no op, for a
/// ``setting`` that is none of the op's or whose value is no op, and
/// ``OpRefusedError``, a ``ValueError``, naming the setting for an ``OP`` the
/// setting does not take (with the ops it does), an unknown key (with the keys
/// at its level), a value of the wrong type or out of its range, a key given
/// twice, and settings the op refuses.
#[pyfunction]
#[pyo3(signature = (op_id, text, *, setting = None))]
fn parse_op_text(
    py: Python<'_>,
    op_id: &str,
    text: &str,
    setting: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let op = find(op_id)?;
    let params = match setting {
        None => op
            .params_schema()
            .parse_given_text(text)
            .map_err(|e| op_err(e.into()))?,
        Some(setting) => {
            let choice = choice_of(op, setting)?
                .parse_text(text)
                .map_err(|e| op_err(e.into()))?;
            json!({ setting: choice })
        }
    };
    op.check_params(&params).map_err(op_err)?;
    serde_to_py(py, &params)
}

/// Where the SIFT index of the reconstruction file ``sfmr_path`` is, as a
/// ``pathlib.Path``: the ``.sfmr``'s sibling named after its stem,
/// ``<dir>/<stem>-sift-index.kdf``, which is where SfM Explorer's *Build
/// Index Files* writes it. The file need not exist. It is what :func:`run`
/// takes as ``sift_index_file``.
///
/// Raises ``ValueError`` for a path with no file name.
#[pyfunction]
fn sift_index_path(sfmr_path: PathBuf) -> PyResult<PathBuf> {
    sfmtool_core::bench::sift_index_path(&sfmr_path).ok_or_else(|| {
        value_err(format!(
            "{} has no file name to name an index after",
            sfmr_path.display()
        ))
    })
}

/// Register `OPS`, `OpRun`, `OpRefusedError`, the functions that take an op's
/// id and the function of each op on the `sfmtool.ops` submodule.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOpRun>()?;
    m.add_function(wrap_pyfunction!(run_op, m)?)?;
    m.add_function(wrap_pyfunction!(op_info, m)?)?;
    m.add_function(wrap_pyfunction!(op_help, m)?)?;
    m.add_function(wrap_pyfunction!(parse_op_text, m)?)?;
    m.add_function(wrap_pyfunction!(sift_index_path, m)?)?;
    let ids = registry::OPS.iter().map(|op| op.id());
    m.add("OpRefusedError", m.py().get_type::<OpRefusedError>())?;
    m.add("OPS", PyTuple::new(m.py(), ids)?)?;
    functions::register(m)
}
