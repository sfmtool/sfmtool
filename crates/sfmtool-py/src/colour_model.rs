// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Python form of a `.sfmr` file's colour model, as `read_sfmr` returns
//! it and `write_sfmr` and `SfmrReconstruction.from_data` take it: a dict of
//! the six columns of the `colour_model/` section, named as the file names
//! them, and `"calibration"`, the record of the last joint calibration as a
//! dict, or `None` where no image is calibrated.
//!
//! It is the file's form, for a caller that reads and writes files as dicts.
//! A reconstruction carries its colour model through a load and a save with
//! no Python value involved.

use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_sfmr_format::{
    ColourCalibrationRecord, ColourModelColumns, StoredColourCalibrationOptions,
};

use crate::helpers::{dtype_name, get_item, get_optional_item, py_to_serde, serde_to_py};

/// Extract one required numpy array of a colour model dict, copied into
/// standard (C) layout.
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
            let actual_type = value
                .get_type()
                .qualname()
                .map(|s| s.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            let actual_dtype = dtype_name(&value).unwrap_or_else(|_| "unknown".to_string());
            PyTypeError::new_err(format!(
                "colour_model['{key}'] must be {expected}, got {actual_type} with dtype \
                 {actual_dtype}"
            ))
        })?;
    Ok(array.as_array().as_standard_layout().into_owned())
}

/// Convert a file's colour model into its Python form.
pub(crate) fn colour_model_to_py<'py>(
    py: Python<'py>,
    columns: &ColourModelColumns,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "image_exposure_offsets",
        columns.image_exposure_offsets.clone().into_pyarray(py),
    )?;
    d.set_item(
        "image_channel_offsets_rgb",
        columns.image_channel_offsets_rgb.clone().into_pyarray(py),
    )?;
    d.set_item(
        "image_status",
        columns.image_status.clone().into_pyarray(py),
    )?;
    d.set_item(
        "image_record_standard_errors_rgb",
        columns
            .image_record_standard_errors_rgb
            .clone()
            .into_pyarray(py),
    )?;
    d.set_item(
        "camera_vignetting_rgb_r2_r4_r6",
        columns
            .camera_vignetting_rgb_r2_r4_r6
            .clone()
            .into_pyarray(py),
    )?;
    d.set_item(
        "camera_vignetting_covered_radii",
        columns
            .camera_vignetting_covered_radii
            .clone()
            .into_pyarray(py),
    )?;
    match &columns.calibration {
        None => d.set_item("calibration", py.None())?,
        Some(record) => {
            let c = PyDict::new(py);
            c.set_item(
                "image_connected_sets",
                ndarray::Array1::from_vec(record.image_connected_sets.clone()).into_pyarray(py),
            )?;
            c.set_item("point_count", record.point_count)?;
            c.set_item("observation_count", record.observation_count)?;
            c.set_item(
                "held_out_leftover_stops_rgb",
                record.held_out_leftover_stops_rgb,
            )?;
            c.set_item(
                "held_out_leftover_common_stops",
                record.held_out_leftover_common_stops,
            )?;
            c.set_item(
                "held_out_leftover_chromatic_stops",
                record.held_out_leftover_chromatic_stops,
            )?;
            let o = PyDict::new(py);
            let options = &record.options;
            o.set_item("min_observations", options.min_observations)?;
            o.set_item("min_texels", options.min_texels)?;
            o.set_item("trim_share", options.trim_share)?;
            o.set_item("max_rounds", options.max_rounds)?;
            o.set_item("tolerance_stops", options.tolerance_stops)?;
            let sampler = serde_json::to_value(options.sampler)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            o.set_item("sampler", serde_to_py(py, &sampler)?)?;
            o.set_item("anisotropic_threshold", options.anisotropic_threshold)?;
            c.set_item("options", o)?;
            d.set_item("calibration", c)?;
        }
    }
    Ok(d)
}

/// The colour model a data dict carries under `"colour_model"`, or `None`
/// for a dict without the key or with `None` there, which is the identity
/// model with no image calibrated. The values are checked where the columns
/// are used, by the format's own rules.
pub(crate) fn extract_colour_model(
    py: Python<'_>,
    data: &Bound<'_, PyDict>,
) -> PyResult<Option<ColourModelColumns>> {
    let Some(value) = get_optional_item(data, "colour_model")? else {
        return Ok(None);
    };
    let d = value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("colour_model must be a dict or None"))?;
    let calibration = match get_optional_item(d, "calibration")? {
        None => None,
        Some(value) => {
            let c = value.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("colour_model['calibration'] must be a dict or None")
            })?;
            let options_value = get_item(c, "options")?;
            let o = options_value.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("colour_model['calibration']['options'] must be a dict")
            })?;
            let sampler = serde_json::from_value(py_to_serde(py, &get_item(o, "sampler")?)?)
                .map_err(|e| {
                    PyValueError::new_err(format!(
                        "colour_model['calibration']['options']['sampler']: {e}"
                    ))
                })?;
            Some(ColourCalibrationRecord {
                image_connected_sets: extract_array::<u32, ndarray::Ix1>(
                    c,
                    "image_connected_sets",
                    "a 1D uint32 array",
                )
                .map(|a| a.to_vec())?,
                point_count: get_item(c, "point_count")?.extract()?,
                observation_count: get_item(c, "observation_count")?.extract()?,
                held_out_leftover_stops_rgb: get_item(c, "held_out_leftover_stops_rgb")?
                    .extract()?,
                held_out_leftover_common_stops: get_item(c, "held_out_leftover_common_stops")?
                    .extract()?,
                held_out_leftover_chromatic_stops: get_item(
                    c,
                    "held_out_leftover_chromatic_stops",
                )?
                .extract()?,
                options: StoredColourCalibrationOptions {
                    min_observations: get_item(o, "min_observations")?.extract()?,
                    min_texels: get_item(o, "min_texels")?.extract()?,
                    trim_share: get_item(o, "trim_share")?.extract()?,
                    max_rounds: get_item(o, "max_rounds")?.extract()?,
                    tolerance_stops: get_item(o, "tolerance_stops")?.extract()?,
                    sampler,
                    anisotropic_threshold: get_optional_item(o, "anisotropic_threshold")?
                        .map(|v| v.extract())
                        .transpose()?,
                },
            })
        }
    };
    Ok(Some(ColourModelColumns {
        image_exposure_offsets: extract_array(d, "image_exposure_offsets", "a 1D float32 array")?,
        image_channel_offsets_rgb: extract_array(
            d,
            "image_channel_offsets_rgb",
            "a 2D float32 array",
        )?,
        image_status: extract_array(d, "image_status", "a 1D uint8 array")?,
        image_record_standard_errors_rgb: extract_array(
            d,
            "image_record_standard_errors_rgb",
            "a 2D float32 array",
        )?,
        camera_vignetting_rgb_r2_r4_r6: extract_array(
            d,
            "camera_vignetting_rgb_r2_r4_r6",
            "a 3D float32 array",
        )?,
        camera_vignetting_covered_radii: extract_array(
            d,
            "camera_vignetting_covered_radii",
            "a 1D float32 array",
        )?,
        calibration,
    }))
}
