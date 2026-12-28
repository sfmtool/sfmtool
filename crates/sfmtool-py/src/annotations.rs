// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Python form of a reconstruction's geometric annotations: a dict with
//! one key per kind present, each holding that kind's columns named as the
//! `.sfmr` file names them, or `None` when there are none. The one kind is
//! `"edge"`, a dict of the six `annotations/edge/` columns; a kind that is
//! absent has no key. `read_sfmr`, `write_sfmr`, `SfmrReconstruction.from_data`
//! and `clone_with_changes(annotations=...)` all take this one form.

use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_sfmr_format::{AnnotationsData, EdgeAnnotationsData};

use crate::helpers::{dtype_name, get_item, get_optional_item};

/// The keys of the kinds of annotation, as the `.sfmr` file names their
/// subdirectories of `annotations/`.
pub(crate) const KIND_KEYS: [&str; 1] = ["edge"];

/// The keys of the edge kind's six columns, as the `.sfmr` file names them.
pub(crate) const EDGE_COLUMN_KEYS: [&str; 6] = [
    "vertex_counts",
    "image_indexes",
    "vertices_xy",
    "vertex_tangents_xy",
    "vertex_sides_left_right",
    "labels",
];

/// The qualified name of `value`'s type, for an error message.
fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .qualname()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

/// Extract one required numpy array from an edge dict, copied into standard
/// (C) layout so Fortran-ordered and strided inputs work unchanged.
fn extract_array<'py, T, D>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    expected: &str,
) -> PyResult<ndarray::Array<T, D>>
where
    T: numpy::Element + Clone,
    D: ndarray::Dimension,
{
    let value = get_item(dict, key)?;
    let array = value
        .extract::<numpy::PyReadonlyArray<'py, T, D>>()
        .map_err(|_| {
            let actual_type = type_name(&value);
            let actual_dtype = dtype_name(&value).unwrap_or_else(|_| "unknown".to_string());
            PyTypeError::new_err(format!(
                "annotations['edge']['{key}'] must be {expected}, got {actual_type} with dtype \
                 {actual_dtype}"
            ))
        })?;
    Ok(array.as_array().as_standard_layout().into_owned())
}

/// Convert `EdgeAnnotationsData` into a Python dict of fresh numpy arrays and
/// `labels` (`list[str]`).
fn edge_annotations_to_py<'py>(
    py: Python<'py>,
    edges: &EdgeAnnotationsData,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "vertex_counts",
        edges.vertex_counts.clone().into_pyarray(py),
    )?;
    d.set_item(
        "image_indexes",
        edges.image_indexes.clone().into_pyarray(py),
    )?;
    d.set_item("vertices_xy", edges.vertices_xy.clone().into_pyarray(py))?;
    d.set_item(
        "vertex_tangents_xy",
        edges.vertex_tangents_xy.clone().into_pyarray(py),
    )?;
    d.set_item(
        "vertex_sides_left_right",
        edges.vertex_sides_left_right.clone().into_pyarray(py),
    )?;
    d.set_item("labels", &edges.labels)?;
    Ok(d)
}

/// Convert `AnnotationsData` into its Python form: `None` when no kind is
/// present, else a dict with a key for each kind that is.
pub(crate) fn annotations_to_py<'py>(
    py: Python<'py>,
    annotations: &AnnotationsData,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if annotations.is_empty() {
        return Ok(None);
    }
    let d = PyDict::new(py);
    if let Some(edge) = &annotations.edge {
        d.set_item("edge", edge_annotations_to_py(py, edge)?)?;
    }
    Ok(Some(d))
}

/// Convert the Python form of the edge kind into `EdgeAnnotationsData`.
fn edge_annotations_from_py(value: &Bound<'_, PyAny>) -> PyResult<EdgeAnnotationsData> {
    let d = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "annotations['edge'] must be a dict, got {}",
            type_name(value)
        ))
    })?;

    let vertex_counts =
        extract_array::<u32, ndarray::Ix1>(d, "vertex_counts", "a 1D uint32 array")?;
    let image_indexes =
        extract_array::<u32, ndarray::Ix1>(d, "image_indexes", "a 1D uint32 array")?;
    let vertices_xy = extract_array::<f32, ndarray::Ix2>(d, "vertices_xy", "a 2D float32 array")?;
    let vertex_tangents_xy =
        extract_array::<f32, ndarray::Ix2>(d, "vertex_tangents_xy", "a 2D float32 array")?;
    let vertex_sides_left_right =
        extract_array::<u8, ndarray::Ix2>(d, "vertex_sides_left_right", "a 2D uint8 array")?;

    let labels_obj = get_item(d, "labels")?;
    let labels_list = labels_obj.cast::<PyList>().map_err(|_| {
        PyTypeError::new_err(format!(
            "annotations['edge']['labels'] must be a list of str, got {}",
            type_name(&labels_obj)
        ))
    })?;
    let mut labels = Vec::with_capacity(labels_list.len());
    for (i, item) in labels_list.iter().enumerate() {
        let s: String = item.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "annotations['edge']['labels'][{i}] must be str, got {}",
                type_name(&item)
            ))
        })?;
        labels.push(s);
    }

    for key in d.keys() {
        let valid = key
            .extract::<String>()
            .ok()
            .is_some_and(|k| EDGE_COLUMN_KEYS.contains(&k.as_str()));
        if !valid {
            return Err(PyValueError::new_err(format!(
                "annotations['edge'] has unexpected key {key:?}; expected keys are \
                 {EDGE_COLUMN_KEYS:?}"
            )));
        }
    }

    Ok(EdgeAnnotationsData {
        vertex_counts,
        image_indexes,
        vertices_xy,
        vertex_tangents_xy,
        vertex_sides_left_right,
        labels,
    })
}

/// Convert the Python form of a reconstruction's annotations (a dict of
/// kinds, or `None`) into `AnnotationsData`.
///
/// Raises `TypeError` for a non-dict value or kind, a wrong array dtype/rank,
/// or non-list / non-str `labels`; `KeyError` for a missing required column;
/// and `ValueError` for an unknown kind or column key, or for a dict naming no
/// kind (`None` is the form for no annotations). Value and shape constraints
/// (at least one edge, at least two vertices per edge, consistent column
/// lengths, in-bounds image indexes and pixels, unit tangents, side flags of
/// `0` or `1` with one set, labels that are not empty) are enforced by
/// `sfmtool_sfmr_format::validate_annotations`.
pub(crate) fn annotations_from_py(value: &Bound<'_, PyAny>) -> PyResult<AnnotationsData> {
    if value.is_none() {
        return Ok(AnnotationsData::default());
    }
    let d = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "annotations must be a dict of kinds or None, got {}",
            type_name(value)
        ))
    })?;
    for key in d.keys() {
        let valid = key
            .extract::<String>()
            .ok()
            .is_some_and(|k| KIND_KEYS.contains(&k.as_str()));
        if !valid {
            return Err(PyValueError::new_err(format!(
                "annotations has unexpected kind {key:?}; the kinds are {KIND_KEYS:?}"
            )));
        }
    }
    let edge = d
        .get_item("edge")?
        .map(|v| edge_annotations_from_py(&v))
        .transpose()?;
    let annotations = AnnotationsData { edge };
    if annotations.is_empty() {
        return Err(PyValueError::new_err(
            "annotations names no kind; pass None when there are no annotations",
        ));
    }
    Ok(annotations)
}

/// Extract optional `"annotations"` from an `.sfmr` data dict.
///
/// Returns no annotations when `"annotations"` is absent or `None`.
pub(crate) fn extract_annotations(data: &Bound<'_, PyDict>) -> PyResult<AnnotationsData> {
    match get_optional_item(data, "annotations")? {
        Some(value) => annotations_from_py(&value),
        None => Ok(AnnotationsData::default()),
    }
}
