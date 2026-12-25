// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A Python function for each op that [`run`](super::run_op) can run, named by
//! the op's id and made from the registry when the module is imported: its
//! keywords, their defaults and its docstring are the op's schema. See
//! `specs/ops.md` § "The surfaces".

use std::ffi::{CStr, CString};

use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};

use sfmtool_ops::{edits_one_reconstruction, registry, DynOp};
use sfmtool_params::serde_json::{Map, Value};
use sfmtool_params::{plain_text, Field, FieldType, ParamPath, Schema};

use super::{run_checked, PyOpRun, RunArguments};
use crate::helpers::{py_to_json, serde_to_py};

/// The name a function's module object holds what the function calls under.
const CALL: &CStr = c"call";

/// The width a docstring is wrapped to.
const DOC_WIDTH: usize = 79;

/// Adds to `m` the function of each op that takes one reconstruction and
/// writes its next version, which is what `run` takes.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for op in registry::OPS.iter().copied() {
        if edits_one_reconstruction(op) {
            m.add_function(function(m, op)?)?;
        }
    }
    Ok(())
}

/// The function of `op`.
///
/// `inspect`, `pydoc` and `pickle` take a builtin whose `__self__` is a module
/// for a function of that module, and one with any other `__self__`, such as
/// what [`PyCFunction::new_closure`] makes, for a method. So the closure that
/// runs the op is held by a module object of the function's own, named as `m`
/// is, and the function forwards to it.
fn function<'py>(
    m: &Bound<'py, PyModule>,
    op: &'static dyn DynOp,
) -> PyResult<Bound<'py, PyCFunction>> {
    let py = m.py();
    let call =
        PyCFunction::new_closure(py, None, None, move |args, kwargs| call(op, args, kwargs))?;
    let holder = PyModule::new(py, m.name()?.to_str()?)?;
    holder.setattr(CALL.to_string_lossy(), call)?;
    let doc = format!("{}{}\n--\n\n{}", op.id(), signature(py, op)?, doc(py, op)?);
    // CPython keeps the two pointers for as long as the function lives, which
    // is the life of the process.
    let name: &'static CStr = Box::leak(CString::new(op.id())?.into_boxed_c_str());
    let doc: &'static CStr = Box::leak(CString::new(doc)?.into_boxed_c_str());
    PyCFunction::new_with_keywords(py, forward, name, doc, Some(&holder))
}

/// Calls the closure that `holder`, the function's module object, holds.
unsafe extern "C" fn forward(
    holder: *mut ffi::PyObject,
    args: *mut ffi::PyObject,
    kwargs: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: CPython calls this attached to the interpreter, with the module
    // the function was made with, a tuple, and a dict or null, which are what
    // `PyObject_Call` takes. A null result has its exception set. No Rust code
    // that can panic runs here; the closure's trampoline catches its panics.
    unsafe {
        let call = ffi::PyObject_GetAttrString(holder, CALL.as_ptr());
        if call.is_null() {
            return call;
        }
        let result = ffi::PyObject_Call(call, args, kwargs);
        ffi::Py_DECREF(call);
        result
    }
}

/// Runs `op` on the arguments of a call of its function: each keyword that is
/// no argument of the run is a setting, which the op's own check takes or
/// refuses.
fn call(
    op: &dyn DynOp,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyOpRun> {
    let id = op.id();
    if args.len() > 1 {
        return Err(PyTypeError::new_err(format!(
            "{id}() takes 1 positional argument but {} were given",
            args.len()
        )));
    }
    let mut reconstruction = args.iter().next();
    let (mut images, mut cache, mut sift_index_file, mut progress) = (None, None, None, None);
    let mut params = Map::new();
    // A copy, since reading a setting can run Python code that changes the dict,
    // which a caller of `_thread.start_new_thread` holds, and PyO3's iterator
    // panics on a dict that changed.
    let kwargs = kwargs.map(|kwargs| kwargs.copy()).transpose()?;
    for (key, value) in kwargs.iter().flatten() {
        let key: String = key.extract()?;
        match key.as_str() {
            "reconstruction" if reconstruction.is_some() => {
                return Err(PyTypeError::new_err(format!(
                    "{id}() got multiple values for argument 'reconstruction'"
                )))
            }
            "reconstruction" => reconstruction = Some(value),
            "images" => images = Some(value).filter(|value| !value.is_none()),
            "cache" => cache = argument(&value, "cache")?,
            "sift_index_file" => sift_index_file = argument(&value, "sift_index_file")?,
            "progress" => progress = argument(&value, "progress")?,
            _ => {
                let value = py_to_json(&value, &key)?;
                params.insert(key, value);
            }
        }
    }
    let Some(reconstruction) = reconstruction else {
        return Err(PyTypeError::new_err(format!(
            "{id}() missing 1 required positional argument: 'reconstruction'"
        )));
    };
    let reconstruction = argument(&reconstruction, "reconstruction")?;
    run_checked(
        args.py(),
        op,
        reconstruction,
        &Value::Object(params),
        &ParamPath::root(),
        RunArguments {
            images: images.as_ref(),
            cache,
            sift_index_file,
            progress,
        },
    )
}

/// `value`, the argument `name`, as a `T`, with the error a `#[pyfunction]`
/// raises for a value of another type, whose note names the argument.
fn argument<'py, T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>>(
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    value
        .extract()
        .map_err(|e: <T as FromPyObject<'_, 'py>>::Error| {
            let e: PyErr = e.into();
            let note = format!("while processing '{name}'");
            // Without the note where Python cannot add it.
            let _ = e.value(value.py()).call_method1("add_note", (note,));
            e
        })
}

/// The signature of the function of `op`: the reconstruction, each setting at
/// its default, and what `run` takes besides.
fn signature(py: Python<'_>, op: &dyn DynOp) -> PyResult<String> {
    let mut out = String::from("(reconstruction, *");
    for field in &op.params_schema().fields {
        let default = python_text(py, &field.default)?;
        out.push_str(&format!(", {}={default}", field.name));
    }
    out.push_str(", images=None, cache=None, sift_index_file=None, progress=None)");
    Ok(out)
}

/// `value` as Python writes it.
fn python_text(py: Python<'_>, value: &Value) -> PyResult<String> {
    Ok(serde_to_py(py, value)?.bind(py).repr()?.to_string())
}

/// The docstring of the function of `op`.
fn doc(py: Python<'_>, op: &dyn DynOp) -> PyResult<String> {
    let id = op.id();
    let meta = op.meta();
    let mut out = String::new();
    write_wrapped(&mut out, 0, &format!("{}.", meta.title));
    write_wrapped(&mut out, 0, meta.doc);
    if !meta.good_for.is_empty() {
        write_wrapped(&mut out, 0, &format!("Good for: {}", meta.good_for));
    }
    write_wrapped(
        &mut out,
        0,
        &format!(
            "It calls what ``run(\"{id}\", ...)`` calls, and returns and raises the same: an \
             :class:`OpRun`, and ``OpRefusedError`` for what the op refuses, a keyword that is \
             none of its settings included."
        ),
    );
    write_wrapped(
        &mut out,
        0,
        "- ``reconstruction``: the :class:`~sfmtool.reconstruction.EditedReconstruction` the op \
         runs on, which is not changed.",
    );
    write_fields(py, &mut out, 0, &op.params_schema())?;
    let (images, cache) = match op.reads().photographs {
        None => {
            let unused = "not used, since the op reads no photograph.";
            (unused, unused)
        }
        Some(_) => (
            "the photographs, one decoded image per image of the reconstruction or an \
             :class:`~sfmtool.patches.ImagePyramidSet`, for a caller that holds them; when \
             ``None``, the run reads the files.",
            "the :class:`~sfmtool.photographs.PhotographCache` the run reads the files through; \
             when ``None``, one of its own.",
        ),
    };
    write_wrapped(&mut out, 0, &format!("- ``images``: {images}"));
    write_wrapped(&mut out, 0, &format!("- ``cache``: {cache}"));
    let sift_index_file = if op.reads().sift_index {
        "the path of the reconstruction's SIFT index file, which :func:`sift_index_path` \
         names for a ``.sfmr`` file, for a run that reads the index; when ``None``, the run \
         has no index file."
    } else {
        "not used, since the op does not read the SIFT index."
    };
    write_wrapped(
        &mut out,
        0,
        &format!("- ``sift_index_file``: {sift_index_file}"),
    );
    write_wrapped(
        &mut out,
        0,
        "- ``progress``: a :class:`sfmtool.progress.Progress`, which receives what the run \
         reports and stops it when cancelled.",
    );
    Ok(out.trim_end().to_owned())
}

/// Writes an item per field of `schema`: its name, what it takes, its range,
/// unit and default, and its doc.
fn write_fields(py: Python<'_>, out: &mut String, indent: usize, schema: &Schema) -> PyResult<()> {
    for field in &schema.fields {
        let mut takes = type_text(&field.field_type);
        if field.allow_non_finite {
            takes.push_str(", infinite or NaN too");
        }
        if let Some(range) = field.range {
            takes.push_str(&format!(", ``{range}``"));
        }
        if let Some(unit) = field.unit {
            takes.push_str(&format!(", {unit}"));
        }
        let default = python_text(py, &field.default)?;
        let doc = plain_text(field.doc);
        let mut paragraphs = doc.split("\n\n");
        let first = paragraphs.next().unwrap_or_default();
        write_wrapped(
            out,
            indent,
            &format!(
                "- ``{}`` ({takes}, default ``{default}``): {first}",
                field.name
            ),
        );
        for paragraph in paragraphs {
            write_wrapped(out, indent + 2, paragraph);
        }
        write_inner(py, out, indent + 2, field)?;
    }
    Ok(())
}

/// Writes what the dict of a group holds, or what a choice chooses from. The
/// settings of an alternative are left to `op_help`.
fn write_inner(py: Python<'_>, out: &mut String, indent: usize, field: &Field) -> PyResult<()> {
    let mut inner = &field.field_type;
    while let FieldType::Optional(item) | FieldType::List(item) = inner {
        inner = item;
    }
    let (says, alternatives): (_, Vec<_>) = match inner {
        FieldType::Struct(schema) => {
            write_wrapped(
                out,
                indent,
                "The keys of the dict, each of which can be left out:",
            );
            return write_fields(py, out, indent, schema);
        }
        FieldType::OpChoice(choice) => (
            "The dict is ``{\"op\": ID, \"params\": {...}}``, and ``params``, that op's settings, \
             can be left out. ``op_help(ID)`` describes them. The ops:",
            (choice.members.iter())
                .map(|member| (member.id, member.good_for))
                .collect(),
        ),
        FieldType::TaggedVariant { variants } => (
            "The dict is ``{\"kind\": KIND, ...}`` with that kind's settings, which ``op_help`` \
             of this op describes. The kinds:",
            (variants.iter())
                .map(|variant| match variant.good_for {
                    "" => (variant.name, variant.doc),
                    good_for => (variant.name, good_for),
                })
                .collect(),
        ),
        _ => return Ok(()),
    };
    write_wrapped(out, indent, says);
    for (name, text) in alternatives {
        let text = plain_text(text);
        write_wrapped(out, indent, &format!("- ``{name}``: {text}"));
    }
    Ok(())
}

/// The Python type of a setting's value, in a few words.
fn type_text(field_type: &FieldType) -> String {
    match field_type {
        FieldType::Bool => "bool".to_owned(),
        FieldType::Integer { .. } => "int".to_owned(),
        FieldType::Float { .. } => "float".to_owned(),
        FieldType::String => "str".to_owned(),
        FieldType::Enum { variants } => {
            let names: Vec<String> = (variants.iter())
                .map(|variant| format!("``'{}'``", variant.name))
                .collect();
            names.join(" or ")
        }
        FieldType::Optional(item) => format!("{} or None", type_text(item)),
        FieldType::List(item) => format!("list of {}", type_text(item)),
        // A group and the two choices.
        _ => "dict".to_owned(),
    }
}

/// Writes `text` as a paragraph wrapped to [`DOC_WIDTH`] and indented by
/// `indent`, and the lines after the first of a list item by two more, then a
/// blank line.
fn write_wrapped(out: &mut String, indent: usize, text: &str) {
    let hanging = if text.starts_with("- ") { 2 } else { 0 };
    let mut width = 0;
    for word in text.split_whitespace() {
        let length = word.chars().count();
        if width == 0 {
            out.push_str(&" ".repeat(indent));
            width = indent;
        } else if width + 1 + length > DOC_WIDTH {
            out.push('\n');
            out.push_str(&" ".repeat(indent + hanging));
            width = indent + hanging;
        } else {
            out.push(' ');
            width += 1;
        }
        out.push_str(word);
        width += length;
    }
    out.push_str("\n\n");
}
