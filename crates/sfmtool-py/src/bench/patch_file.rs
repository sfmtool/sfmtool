// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench's patch files: saving one track or one point of a version to a
//! `.sfmr-patch.json` file, and loading such a file as an editable track
//! (see ``specs/core/bench/patch-file.md``).

use std::path::PathBuf;
use std::sync::Mutex;

use pyo3::exceptions::{PyIndexError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::bench::{
    load_patch as core_load_patch, load_patch_on_bench as core_load_patch_on_bench,
    save_patch as core_save_patch, save_point_patch as core_save_point_patch, LoadPatchOptions,
    LoadPatchReport, PatchFileError, SavePatchReport,
};
use sfmtool_core::progress::{Event, Level, Progress};

use super::{PyBench, PyEditableTrack};
use crate::format_errors::{read_err, write_err};
use crate::reconstruction::edited::PyEditedReconstruction;

/// The Python exception for a refused save or load. A format error is raised
/// as the format bindings raise it, a read's on a load and a write's on a
/// save.
fn patch_file_err(e: PatchFileError, saving: bool) -> PyErr {
    match e {
        PatchFileError::Format(e) if saving => write_err(e),
        PatchFileError::Format(e) => read_err(e),
        e @ PatchFileError::NoSuchPoint { .. } => PyIndexError::new_err(e.to_string()),
        e => PyValueError::new_err(e.to_string()),
    }
}

fn save_report_to_py<'py>(
    py: Python<'py>,
    report: &SavePatchReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("point_index", report.point_index)?;
    d.set_item("content_xxh128", report.content_xxh128.clone())?;
    Ok(d)
}

fn report_to_py<'py>(py: Python<'py>, r: &LoadPatchReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("point_index", r.point_index)?;
    d.set_item(
        "image_names",
        r.observations
            .iter()
            .map(|o| o.image_name.as_str())
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "image_indexes",
        r.observations
            .iter()
            .map(|o| o.image_index)
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "camera_center_distances",
        r.observations
            .iter()
            .map(|o| o.camera_center_distance)
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "reprojection_errors_px",
        r.observations
            .iter()
            .map(|o| o.reprojection_error_px)
            .collect::<Vec<_>>(),
    )?;
    d.set_item("missing_image_names", r.missing_image_names.clone())?;
    d.set_item("max_camera_center_distance", r.max_camera_center_distance)?;
    d.set_item("camera_center_tolerance", r.camera_center_tolerance)?;
    d.set_item(
        "median_reprojection_error_px",
        r.median_reprojection_error_px,
    )?;
    d.set_item("max_reprojection_error_px", r.max_reprojection_error_px)?;
    d.set_item(
        "median_reprojection_tolerance_px",
        r.median_reprojection_tolerance_px,
    )?;
    d.set_item(
        "max_reprojection_tolerance_px",
        r.max_reprojection_tolerance_px,
    )?;
    d.set_item("patch_surface", r.patch_surface.name())?;
    d.set_item("patch_bitmap", r.patch_bitmap.name())?;
    d.set_item("patch_frame_kept", r.patch_frame_kept)?;
    d.set_item("warnings", r.warnings.clone())?;
    Ok(d)
}

/// A progress callback that keeps every warning it is told.
fn warnings_to(store: &Mutex<Vec<String>>) -> impl Fn(Event<'_>) + Sync + '_ {
    move |event| {
        if let Event::Message {
            level: Level::Warn,
            text,
            ..
        } = event
        {
            store
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(text.to_owned());
        }
    }
}

/// Raise the warnings a load collected, as ``UserWarning``.
fn raise_warnings(py: Python<'_>, warnings: Vec<String>) -> PyResult<()> {
    let category = py.get_type::<PyUserWarning>();
    for text in warnings {
        let message =
            std::ffi::CString::new(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        PyErr::warn(py, &category, &message, 1)?;
    }
    Ok(())
}

/// Write `track` to `path` as a `.sfmr-patch.json` file, read against
/// `edited`.
///
/// The file holds the track's ``in`` observations, in track order, with the
/// context's camera poses, image names, world unit and patch columns. Its
/// ``source`` is the track's provenance where it has one -- the point it was
/// benched from, or the file it was loaded from -- and otherwise a value read
/// from no file at the track's origin index, or `0` without one.
///
/// Returns a report with ``point_index`` and ``content_xxh128``, the source
/// the file names.
///
/// Raises ``IndexError`` for a track that names an image the reconstruction
/// does not hold, ``ValueError`` for a track that cannot be saved, and
/// ``OSError`` where the file cannot be written.
#[pyfunction]
fn save_patch(
    py: Python<'_>,
    edited: &PyEditedReconstruction,
    track: &PyEditableTrack,
    path: PathBuf,
) -> PyResult<Py<PyDict>> {
    let report = py
        .detach(|| core_save_patch(&edited.inner, &track.inner, &path))
        .map_err(|e| patch_file_err(e, true))?;
    Ok(save_report_to_py(py, &report)?.unbind())
}

/// Write point `point` of `edited` to `path` as a `.sfmr-patch.json` file.
///
/// A point the version has not edited is saved from its base, so the file
/// names the base's content hash and the point's index in it. A point an edit
/// added or rewrote is saved from the version materialised, so the file's
/// index is the one a save of the version gives it and the file names no
/// content hash. The reference observation is the one a save of that value
/// writes.
///
/// Returns a report with ``point_index`` and ``content_xxh128``, the source
/// the file names.
///
/// Raises ``IndexError`` for a point index past the points, ``ValueError``
/// for a point that cannot be saved, and ``OSError`` where the file cannot be
/// written.
#[pyfunction]
fn save_point_patch(
    py: Python<'_>,
    edited: &PyEditedReconstruction,
    point: u32,
    path: PathBuf,
) -> PyResult<Py<PyDict>> {
    let report = py
        .detach(|| core_save_point_patch(&edited.inner, point, &path))
        .map_err(|e| patch_file_err(e, true))?;
    Ok(save_report_to_py(py, &report)?.unbind())
}

/// Read the `.sfmr-patch.json` file at `path` as an editable track, with the
/// report of how well it matches `edited`.
///
/// The track's observations are the file's observations whose image the
/// target holds, in the file's order, each ``in`` and pinned. Its
/// :attr:`EditableTrack.source` is the file's, and its
/// :attr:`EditableTrack.origin` is ``None`` unless `origin_version` names a
/// version, so by default a :func:`commit` of it appends a point. Nothing is
/// added to `edited`.
///
/// `origin_version` sets the origin to the file's source point index at that
/// version. Set it only when `edited` is that version, so the source index
/// names the same point there.
///
/// Returns ``(EditableTrack, report)``. The report carries
/// ``point_index`` (``None``, since a load adds no point), per loaded
/// observation ``image_names``, ``image_indexes``,
/// ``camera_center_distances`` and ``reprojection_errors_px`` (``None`` where
/// not measured), ``missing_image_names``,
/// ``max_camera_center_distance``, ``camera_center_tolerance`` (``None`` for
/// a point at infinity), ``median_reprojection_error_px``,
/// ``max_reprojection_error_px``, ``median_reprojection_tolerance_px``,
/// ``max_reprojection_tolerance_px``, ``patch_surface`` (``"kept"``,
/// ``"unmeasured"`` or ``"not_held"``), ``patch_bitmap`` (``"kept"``,
/// ``"blank"`` or ``"not_held"``), ``patch_frame_kept`` and ``warnings``.
///
/// Raises ``OSError`` where the file cannot be read or breaks a rule of the
/// format, and ``ValueError`` where `edited` identifies its observations by
/// `.sift` features or holds fewer of the file's images than a point needs.
#[pyfunction]
#[pyo3(signature = (edited, path, *, origin_version = None))]
fn load_patch(
    py: Python<'_>,
    edited: &PyEditedReconstruction,
    path: PathBuf,
    origin_version: Option<u64>,
) -> PyResult<(PyEditableTrack, Py<PyAny>)> {
    let options = LoadPatchOptions {
        label: None,
        origin_version,
    };
    let warnings = Mutex::new(Vec::<String>::new());
    let sink = warnings_to(&warnings);
    let (track, report) = py
        .detach(|| core_load_patch(&edited.inner, &path, &options, &Progress::to(&sink)))
        .map_err(|e| patch_file_err(e, false))?;
    drop(sink);
    raise_warnings(py, warnings.into_inner().unwrap_or_else(|e| e.into_inner()))?;
    Ok((
        PyEditableTrack {
            inner: std::sync::Arc::new(track),
        },
        report_to_py(py, &report)?.into_any().unbind(),
    ))
}

/// Read the `.sfmr-patch.json` file at `path` and put its track on `bench`,
/// returning ``(Bench, EditableTrack, report)``.
///
/// `label` is the bench label, minted with a collision suffix where needed;
/// `None` mints ``patch_<source point index>``. `origin_version` is
/// :func:`load_patch`'s. The report is :func:`load_patch`'s.
#[pyfunction]
#[pyo3(signature = (bench, edited, path, *, label = None, origin_version = None))]
fn load_patch_on_bench(
    py: Python<'_>,
    bench: &PyBench,
    edited: &PyEditedReconstruction,
    path: PathBuf,
    label: Option<String>,
    origin_version: Option<u64>,
) -> PyResult<(PyBench, PyEditableTrack, Py<PyAny>)> {
    let options = LoadPatchOptions {
        label,
        origin_version,
    };
    let warnings = Mutex::new(Vec::<String>::new());
    let sink = warnings_to(&warnings);
    let (bench, track, report) = py
        .detach(|| {
            core_load_patch_on_bench(
                &bench.inner,
                &edited.inner,
                &path,
                &options,
                &Progress::to(&sink),
            )
        })
        .map_err(|e| patch_file_err(e, false))?;
    drop(sink);
    raise_warnings(py, warnings.into_inner().unwrap_or_else(|e| e.into_inner()))?;
    Ok((
        PyBench { inner: bench },
        PyEditableTrack {
            inner: std::sync::Arc::new(track),
        },
        report_to_py(py, &report)?.into_any().unbind(),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(save_patch, m)?)?;
    m.add_function(wrap_pyfunction!(save_point_patch, m)?)?;
    m.add_function(wrap_pyfunction!(load_patch, m)?)?;
    m.add_function(wrap_pyfunction!(load_patch_on_bench, m)?)?;
    Ok(())
}
