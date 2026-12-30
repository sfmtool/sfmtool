// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Python form of a reconstruction's annotations: a dict with one key per
//! kind present, each holding that kind's columns named as the `.sfmr` file
//! names them, or `None` when there are none. The kinds are `"distance"`, a
//! dict of the five `annotations/distance/` columns, and `"edge"`, a dict of
//! the six `annotations/edge/` columns; a kind that is absent has no key.
//! `read_sfmr`, `write_sfmr`, `SfmrReconstruction.from_data`,
//! `SfmrReconstruction.annotations` and `clone_with_changes(annotations=...)`
//! all take this one form.

use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_sfmr_format::{AnnotationsData, DistanceAnnotationsData, EdgeAnnotationsData};

use crate::helpers::{dtype_name, extract_labels, get_item, get_optional_item, type_name};

/// The keys of the kinds of annotation, as the `.sfmr` file names their
/// subdirectories of `annotations/`.
pub(crate) const KIND_KEYS: [&str; 2] = ["distance", "edge"];

/// The keys of the distance kind's five columns, as the `.sfmr` file names
/// them.
pub(crate) const DISTANCE_COLUMN_KEYS: [&str; 5] = [
    "distances",
    "units",
    "image_indexes",
    "endpoints_xy",
    "labels",
];

/// The keys of the edge kind's six columns, as the `.sfmr` file names them.
pub(crate) const EDGE_COLUMN_KEYS: [&str; 6] = [
    "vertex_counts",
    "image_indexes",
    "vertices_xy",
    "vertex_tangents_xy",
    "vertex_sides_left_right",
    "labels",
];

/// Extract one required numpy array from the dict of `kind`, copied into
/// standard (C) layout so Fortran-ordered and strided inputs work unchanged.
fn extract_array<'py, T, D>(
    dict: &Bound<'py, PyDict>,
    kind: &str,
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
                "annotations['{kind}']['{key}'] must be {expected}, got {actual_type} with dtype \
                 {actual_dtype}"
            ))
        })?;
    Ok(array.as_array().as_standard_layout().into_owned())
}

/// Refuse a key of the dict of `kind` that is none of its columns.
fn check_column_keys(d: &Bound<'_, PyDict>, kind: &str, columns: &[&str]) -> PyResult<()> {
    for key in d.keys() {
        let valid = key
            .extract::<String>()
            .ok()
            .is_some_and(|k| columns.contains(&k.as_str()));
        if !valid {
            return Err(PyValueError::new_err(format!(
                "annotations['{kind}'] has unexpected key {key:?}; expected keys are {columns:?}"
            )));
        }
    }
    Ok(())
}

/// Convert `DistanceAnnotationsData` into a Python dict of fresh numpy arrays
/// and `labels` (`list[str]`).
pub(crate) fn distance_annotations_to_py<'py>(
    py: Python<'py>,
    distances: &DistanceAnnotationsData,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("distances", distances.distances.clone().into_pyarray(py))?;
    d.set_item("units", distances.units.clone().into_pyarray(py))?;
    d.set_item(
        "image_indexes",
        distances.image_indexes.clone().into_pyarray(py),
    )?;
    d.set_item(
        "endpoints_xy",
        distances.endpoints_xy.clone().into_pyarray(py),
    )?;
    d.set_item("labels", &distances.labels)?;
    Ok(d)
}

/// Convert `EdgeAnnotationsData` into a Python dict of fresh numpy arrays and
/// `labels` (`list[str]`).
pub(crate) fn edge_annotations_to_py<'py>(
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
    if let Some(distance) = &annotations.distance {
        d.set_item("distance", distance_annotations_to_py(py, distance)?)?;
    }
    if let Some(edge) = &annotations.edge {
        d.set_item("edge", edge_annotations_to_py(py, edge)?)?;
    }
    Ok(Some(d))
}

/// Convert the Python form of the distance kind into `DistanceAnnotationsData`.
fn distance_annotations_from_py(value: &Bound<'_, PyAny>) -> PyResult<DistanceAnnotationsData> {
    let d = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "annotations['distance'] must be a dict, got {}",
            type_name(value)
        ))
    })?;

    let kind = "distance";
    let distances = extract_array::<f32, ndarray::Ix1>(d, kind, "distances", "a 1D float32 array")?;
    let units = extract_array::<u8, ndarray::Ix1>(d, kind, "units", "a 1D uint8 array")?;
    let image_indexes =
        extract_array::<u32, ndarray::Ix2>(d, kind, "image_indexes", "a 2D uint32 array")?;
    let endpoints_xy =
        extract_array::<f32, ndarray::Ix3>(d, kind, "endpoints_xy", "a 3D float32 array")?;

    let labels = extract_labels(d, "annotations['distance']")?;
    check_column_keys(d, kind, &DISTANCE_COLUMN_KEYS)?;

    Ok(DistanceAnnotationsData {
        distances,
        units,
        image_indexes,
        endpoints_xy,
        labels,
    })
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
        extract_array::<u32, ndarray::Ix1>(d, "edge", "vertex_counts", "a 1D uint32 array")?;
    let image_indexes =
        extract_array::<u32, ndarray::Ix1>(d, "edge", "image_indexes", "a 1D uint32 array")?;
    let vertices_xy =
        extract_array::<f32, ndarray::Ix2>(d, "edge", "vertices_xy", "a 2D float32 array")?;
    let vertex_tangents_xy =
        extract_array::<f32, ndarray::Ix2>(d, "edge", "vertex_tangents_xy", "a 2D float32 array")?;
    let vertex_sides_left_right = extract_array::<u8, ndarray::Ix2>(
        d,
        "edge",
        "vertex_sides_left_right",
        "a 2D uint8 array",
    )?;

    let labels = extract_labels(d, "annotations['edge']")?;
    check_column_keys(d, "edge", &EDGE_COLUMN_KEYS)?;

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
/// and `ValueError` for an unknown kind or column key, for a dict naming no
/// kind (`None` is the form for no annotations), or for a label that is not
/// Unicode text ([`extract_labels`]). Value and shape constraints
/// (at least one row, consistent column lengths, the rule for a label; for a
/// distance, a positive finite value or NaN for none, a valid unit code, and
/// in-bounds image indexes and endpoint coordinates or an absent endpoint's
/// `0xFFFFFFFF` and NaN coordinates; for an edge, at least two vertices,
/// in-bounds image indexes and pixels, unit tangents, side flags of `0` or `1`
/// with one set) are enforced by `sfmtool_sfmr_format::validate_annotations`,
/// so the arrays carry the file's sentinels as they are.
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
    let distance = d
        .get_item("distance")?
        .map(|v| distance_annotations_from_py(&v))
        .transpose()?;
    let edge = d
        .get_item("edge")?
        .map(|v| edge_annotations_from_py(&v))
        .transpose()?;
    let annotations = AnnotationsData { distance, edge };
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
