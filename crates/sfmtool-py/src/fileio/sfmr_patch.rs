// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for `.sfmr-patch.json` file I/O: one point's patch.
//!
//! The dict is columnar, as the other readers' are: the point's values, and
//! one array per per-observation value with the observations along its first
//! axis. The format crate validates; this file converts types.

use std::path::PathBuf;

use ndarray::{Array2, Array3, Array4, Axis};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_sfmr_format::PatchSurfaceStatus;
use sfmtool_sfmr_patch_format::{
    SfmrPatchData, SfmrPatchMetadata, SfmrPatchObservation, SfmrPatchSource, SfmrPatchSurface,
};

use crate::format_errors::{read_err, write_err};
use crate::helpers::{get_item, get_optional_item};

fn source_to_py<'py>(py: Python<'py>, source: &SfmrPatchSource) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("content_xxh128", source.content_xxh128.as_deref())?;
    d.set_item("point_index", source.point_index)?;
    d.set_item("world_space_unit", source.world_space_unit.as_deref())?;
    Ok(d)
}

fn metadata_to_py<'py>(py: Python<'py>, m: &SfmrPatchMetadata) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", m.version)?;
    d.set_item("source", source_to_py(py, &m.source)?)?;
    d.set_item("resolution", m.resolution)?;
    d.set_item(
        "patch_surface_status",
        m.patch_surface_status.map(PatchSurfaceStatus::name),
    )?;
    d.set_item("has_patch_bitmap", m.has_patch_bitmap)?;
    d.set_item("image_names", m.image_names.clone())?;
    Ok(d)
}

/// The dict `read_sfmr_patch` gives for `data`.
pub(crate) fn sfmr_patch_to_py<'py>(
    py: Python<'py>,
    data: &SfmrPatchData,
) -> PyResult<Bound<'py, PyDict>> {
    let r = data.resolution;
    let m = data.observations.len();
    let d = PyDict::new(py);
    d.set_item(
        "version",
        sfmtool_sfmr_patch_format::SFMR_PATCH_FORMAT_VERSION,
    )?;
    d.set_item("source", source_to_py(py, &data.source)?)?;
    d.set_item(
        "position_xyzw",
        data.position_xyzw.to_vec().into_pyarray(py),
    )?;
    d.set_item("color_rgb", data.color_rgb.to_vec().into_pyarray(py))?;
    d.set_item("rms_reprojection_error_px", data.rms_reprojection_error_px)?;
    d.set_item("normal_confidence", data.normal_confidence)?;
    d.set_item(
        "patch_u_halfvec_xyz",
        data.patch_u_halfvec_xyz.to_vec().into_pyarray(py),
    )?;
    d.set_item(
        "patch_v_halfvec_xyz",
        data.patch_v_halfvec_xyz.to_vec().into_pyarray(py),
    )?;
    d.set_item("resolution", r)?;
    match &data.patch_surface {
        Some(s) => {
            d.set_item("patch_surface_status", s.status.name())?;
            d.set_item(
                "patch_height_codes_y_x",
                s.height_codes_y_x.clone().into_pyarray(py),
            )?;
        }
        None => {
            d.set_item("patch_surface_status", py.None())?;
            d.set_item("patch_height_codes_y_x", py.None())?;
        }
    }
    d.set_item(
        "patch_bitmap_y_x_rgba",
        data.patch_bitmap_y_x_rgba
            .clone()
            .map(|b| b.into_pyarray(py)),
    )?;
    d.set_item("reference_observation", data.reference_observation)?;
    let names: Vec<&str> = data
        .observations
        .iter()
        .map(|o| o.image_name.as_str())
        .collect();
    d.set_item("image_names", names)?;
    let keypoints = Array2::from_shape_fn((m, 2), |(k, c)| data.observations[k].keypoint_xy[c]);
    d.set_item("keypoints_xy", keypoints.into_pyarray(py))?;
    let centers = Array2::from_shape_fn((m, 3), |(k, c)| data.observations[k].camera_center_xyz[c]);
    d.set_item("camera_centers_xyz", centers.into_pyarray(py))?;
    let visibility = data.patch_surface.as_ref().map(|_| {
        Array3::from_shape_fn((m, r, r), |(k, y, x)| {
            data.observations[k]
                .patch_visibility_y_x
                .as_ref()
                .is_some_and(|b| b[[y, x]])
        })
    });
    d.set_item(
        "patch_visibility_y_x",
        visibility.map(|v| v.into_pyarray(py)),
    )?;
    let pixels = Array4::from_shape_fn((m, r, r, 2), |(k, y, x, c)| {
        data.observations[k].texel_pixels_y_x_xy[[y, x, c]]
    });
    d.set_item("texel_pixels_y_x_xy", pixels.into_pyarray(py))?;
    Ok(d)
}

/// The value `write_sfmr_patch` writes, from the dict `read_sfmr_patch`
/// gives. The format crate checks every rule; this only converts.
fn sfmr_patch_from_py(data: &Bound<'_, PyDict>) -> PyResult<SfmrPatchData> {
    fn fixed<const N: usize, T: Copy + numpy::Element>(
        value: Bound<'_, PyAny>,
        key: &str,
    ) -> PyResult<[T; N]> {
        let array: PyReadonlyArray1<T> = value.extract()?;
        let v: Vec<T> = array.as_array().to_vec();
        v.try_into().map_err(|v: Vec<T>| {
            PyValueError::new_err(format!("{key} has {} values, not {N}", v.len()))
        })
    }
    let source: Bound<'_, PyDict> = get_item(data, "source")?.cast_into()?;
    let source = SfmrPatchSource {
        content_xxh128: get_optional_item(&source, "content_xxh128")?
            .map(|v| v.extract())
            .transpose()?,
        point_index: get_item(&source, "point_index")?.extract()?,
        world_space_unit: get_optional_item(&source, "world_space_unit")?
            .map(|v| v.extract())
            .transpose()?,
    };
    let resolution: usize = get_item(data, "resolution")?.extract()?;
    let image_names: Vec<String> = get_item(data, "image_names")?.extract()?;
    let m = image_names.len();
    let keypoints: PyReadonlyArray2<f32> = get_item(data, "keypoints_xy")?.extract()?;
    let keypoints = keypoints.as_array();
    let centers: PyReadonlyArray2<f64> = get_item(data, "camera_centers_xyz")?.extract()?;
    let centers = centers.as_array();
    let pixels: PyReadonlyArray4<f32> = get_item(data, "texel_pixels_y_x_xy")?.extract()?;
    let pixels = pixels.as_array();
    let visibility: Option<PyReadonlyArray3<bool>> =
        get_optional_item(data, "patch_visibility_y_x")?
            .map(|v| v.extract())
            .transpose()?;
    let visibility = visibility.as_ref().map(|v| v.as_array());
    for (key, shape) in [
        ("keypoints_xy", keypoints.shape()),
        ("camera_centers_xyz", centers.shape()),
        ("texel_pixels_y_x_xy", pixels.shape()),
    ] {
        if shape[0] != m {
            return Err(PyValueError::new_err(format!(
                "{key} has {} rows, and image_names {m}",
                shape[0]
            )));
        }
    }
    if keypoints.shape()[1] != 2 || centers.shape()[1] != 3 {
        return Err(PyValueError::new_err(
            "keypoints_xy is (M, 2) and camera_centers_xyz (M, 3)",
        ));
    }
    if let Some(v) = &visibility {
        if v.shape()[0] != m {
            return Err(PyValueError::new_err(format!(
                "patch_visibility_y_x has {} rows, and image_names {m}",
                v.shape()[0]
            )));
        }
    }
    let observations = image_names
        .into_iter()
        .enumerate()
        .map(|(k, image_name)| SfmrPatchObservation {
            image_name,
            keypoint_xy: [keypoints[[k, 0]], keypoints[[k, 1]]],
            camera_center_xyz: [centers[[k, 0]], centers[[k, 1]], centers[[k, 2]]],
            patch_visibility_y_x: visibility
                .as_ref()
                .map(|v| v.index_axis(Axis(0), k).as_standard_layout().into_owned()),
            texel_pixels_y_x_xy: pixels
                .index_axis(Axis(0), k)
                .as_standard_layout()
                .into_owned(),
        })
        .collect();
    let status: Option<String> = get_optional_item(data, "patch_surface_status")?
        .map(|v| v.extract())
        .transpose()?;
    let heights: Option<PyReadonlyArray2<i8>> = get_optional_item(data, "patch_height_codes_y_x")?
        .map(|v| v.extract())
        .transpose()?;
    let patch_surface =
        match (status, heights) {
            (Some(status), Some(heights)) => Some(SfmrPatchSurface {
                status: PatchSurfaceStatus::from_name(&status).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "patch_surface_status is {status:?}, not one of {:?}",
                        PatchSurfaceStatus::NAMES
                    ))
                })?,
                height_codes_y_x: heights.as_array().as_standard_layout().into_owned(),
            }),
            (None, None) => None,
            _ => return Err(PyValueError::new_err(
                "patch_surface_status and patch_height_codes_y_x are given together or both None",
            )),
        };
    let bitmap: Option<PyReadonlyArray3<u8>> = get_optional_item(data, "patch_bitmap_y_x_rgba")?
        .map(|v| v.extract())
        .transpose()?;
    Ok(SfmrPatchData {
        source,
        position_xyzw: fixed(get_item(data, "position_xyzw")?, "position_xyzw")?,
        color_rgb: fixed(get_item(data, "color_rgb")?, "color_rgb")?,
        rms_reprojection_error_px: get_item(data, "rms_reprojection_error_px")?.extract()?,
        normal_confidence: get_optional_item(data, "normal_confidence")?
            .map(|v| v.extract())
            .transpose()?,
        patch_u_halfvec_xyz: fixed(
            get_item(data, "patch_u_halfvec_xyz")?,
            "patch_u_halfvec_xyz",
        )?,
        patch_v_halfvec_xyz: fixed(
            get_item(data, "patch_v_halfvec_xyz")?,
            "patch_v_halfvec_xyz",
        )?,
        resolution,
        patch_surface,
        patch_bitmap_y_x_rgba: bitmap.map(|b| b.as_array().as_standard_layout().into_owned()),
        reference_observation: get_optional_item(data, "reference_observation")?
            .map(|v| v.extract())
            .transpose()?,
        observations,
    })
}

/// Read a `.sfmr-patch.json` file: one point's patch.
///
/// Returns a dict with ``version``; ``source``, a dict of
/// ``content_xxh128`` (the source ``.sfmr``'s, or ``None``), ``point_index``
/// and ``world_space_unit`` (or ``None``); ``position_xyzw`` (``(4,)``
/// float64, ``w`` 1 or 0), ``color_rgb`` (``(3,)`` uint8),
/// ``rms_reprojection_error_px``, ``normal_confidence`` (``0`` to ``255``, or
/// ``None``); ``patch_u_halfvec_xyz`` and
/// ``patch_v_halfvec_xyz`` (``(3,)`` float32); ``resolution`` ``R``;
/// ``patch_surface_status`` (``"measured"``, ``"unmeasured"`` or ``None``)
/// and ``patch_height_codes_y_x`` (``(R, R)`` int8, ``-128`` excluded, or
/// ``None``); ``patch_bitmap_y_x_rgba`` (``(R, R, 4)`` uint8 or ``None``);
/// ``reference_observation`` (an index or ``None``); and, one row per
/// observation in track order, ``image_names``, ``keypoints_xy`` (``(M, 2)``
/// float32), ``camera_centers_xyz`` (``(M, 3)`` float64),
/// ``patch_visibility_y_x`` (``(M, R, R)`` bool, or ``None`` without a patch
/// surface) and ``texel_pixels_y_x_xy`` (``(M, R, R, 2)`` float32, ``NaN``
/// where a texel lands on no pixel).
///
/// Raises ``OSError`` where the file cannot be read, is not JSON of the
/// file's shape, or breaks a rule of the format.
#[pyfunction]
pub fn read_sfmr_patch(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
    let data = sfmtool_sfmr_patch_format::read_sfmr_patch(&path).map_err(read_err)?;
    Ok(sfmr_patch_to_py(py, &data)?.into_any().unbind())
}

/// Read a `.sfmr-patch.json` file's metadata: a dict of ``version``,
/// ``source``, ``resolution``, ``patch_surface_status`` (or ``None``),
/// ``has_patch_bitmap`` and ``image_names``. The whole file is read and
/// checked, as ``read_sfmr_patch`` does.
#[pyfunction]
pub fn read_sfmr_patch_metadata(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
    let metadata = sfmtool_sfmr_patch_format::read_sfmr_patch_metadata(&path).map_err(read_err)?;
    Ok(metadata_to_py(py, &metadata)?.into_any().unbind())
}

/// Write a `.sfmr-patch.json` file from a dict of the shape
/// ``read_sfmr_patch`` gives (its ``version`` is ignored: the writer writes
/// the current one). Raises ``ValueError`` where the data breaks a rule of
/// the format, before anything is written, and ``OSError`` where the file
/// cannot be written.
#[pyfunction]
pub fn write_sfmr_patch(path: PathBuf, data: &Bound<'_, PyDict>) -> PyResult<()> {
    let data = sfmr_patch_from_py(data)?;
    sfmtool_sfmr_patch_format::write_sfmr_patch(&path, &data).map_err(write_err)
}

/// Verify a `.sfmr-patch.json` file. Returns ``(is_valid, error_messages)``;
/// raises ``OSError`` where the file cannot be read.
#[pyfunction]
pub fn verify_sfmr_patch(path: PathBuf) -> PyResult<(bool, Vec<String>)> {
    sfmtool_sfmr_patch_format::verify_sfmr_patch(&path).map_err(read_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_sfmr_patch, m)?)?;
    m.add_function(wrap_pyfunction!(read_sfmr_patch_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(write_sfmr_patch, m)?)?;
    m.add_function(wrap_pyfunction!(verify_sfmr_patch, m)?)?;
    Ok(())
}
