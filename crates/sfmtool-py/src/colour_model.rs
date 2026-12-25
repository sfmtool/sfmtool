// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Python form of a `.sfmr` file's colour model, as `read_sfmr` returns
//! it and `write_sfmr` and `SfmrReconstruction.from_data` take it: a dict of
//! the ten columns of the `colour_model/` section, named as the file names
//! them, and `"calibration"`, the record of the last joint calibration as a
//! dict, or `None` where no image is calibrated.
//!
//! `SfmrReconstruction.colour_model` returns the same dict with read-only
//! arrays, and `clone_with_changes(colour_model=...)` takes it. This module
//! also holds what the reconstruction's calibrations take and return: their
//! settings, and their reports as dicts.

use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::reconstruction::colour_model::{
    ColourCalibration, ColourCalibrationOptions, ImageCalibrationOutcome,
    ImageRecordStandardErrors, UncalibratedImageCalibration, UncalibratedImageReason,
    UncalibratedResponseReason, VignettingNotKeptReason,
};
use sfmtool_sfmr_format::{
    ColourCalibrationRecord, ColourModelColumns, ColourTestNullSource,
    StoredColourCalibrationOptions, StoredColourTest, StoredColourTestOptions,
    ViewDirectionTermFigures,
};

use crate::helpers::{
    dtype_name, get_item, get_optional_item, py_to_serde, read_only, serde_to_py, value_err,
};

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

/// The keys of a colour model dict: the ten columns, as the `.sfmr` file
/// names their entries, and the calibration record.
pub(crate) const COLOUR_MODEL_KEYS: [&str; 11] = [
    "image_exposure_offsets",
    "image_channel_offsets_rgb",
    "image_status",
    "image_exposure_offset_standard_errors",
    "image_channel_offset_standard_errors",
    "camera_vignetting_rgb_r2_r4_r6",
    "camera_vignetting_covered_radii",
    "camera_response_q2",
    "camera_response_covered_levels",
    "camera_response_status",
    "calibration",
];

/// The keys of a colour model dict's `calibration`.
const CALIBRATION_KEYS: [&str; 14] = [
    "image_connected_sets",
    "point_count",
    "observation_count",
    "held_out_leftover_stops_rgb",
    "held_out_leftover_levels_rgb",
    "held_out_leftover_common_stops",
    "held_out_leftover_chromatic_stops",
    "held_out_view_spread_common_stops",
    "held_out_view_spread_chromatic_stops",
    "held_out_record_variance_ratio_common",
    "held_out_record_variance_ratio_chromatic",
    "options",
    "colour_test",
    "view_direction_term",
];

/// The keys of a calibration's `view_direction_term`.
const VIEW_DIRECTION_TERM_KEYS: [&str; 6] = [
    "leftover_stops",
    "leftover_without_term_stops",
    "coefficient_spread_stops",
    "gain_noise_factor",
    "min_views",
    "point_count",
];

/// The keys of a calibration's `colour_test`.
const COLOUR_TEST_KEYS: [&str; 9] = [
    "resolution",
    "noise_floor_variances_levels2",
    "noise_floors_fitted",
    "bar",
    "min_region_texels",
    "null_source",
    "null_pair_count",
    "null_view_count",
    "options",
];

/// The keys of a colour test's `options`.
const COLOUR_TEST_OPTION_KEYS: [&str; 8] = [
    "texel_quantile",
    "view_quantile",
    "min_null_pairs",
    "pair_max_angle_deg",
    "pair_max_scale_ratio",
    "sampler",
    "anisotropic_threshold",
    "view_direction_term",
];

/// The figures of the view-direction terms as their Python dict: the
/// `view_direction_term` object of the file's calibration record, key for
/// key.
fn view_direction_figures_to_py<'py>(
    py: Python<'py>,
    figures: &ViewDirectionTermFigures,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("leftover_stops", figures.leftover_stops)?;
    d.set_item(
        "leftover_without_term_stops",
        figures.leftover_without_term_stops,
    )?;
    d.set_item("coefficient_spread_stops", figures.coefficient_spread_stops)?;
    d.set_item("gain_noise_factor", figures.gain_noise_factor)?;
    d.set_item("min_views", figures.min_views)?;
    d.set_item("point_count", figures.point_count)?;
    Ok(d)
}

/// The figures a calibration dict's `view_direction_term` holds: `None` for
/// `None`, and otherwise a dict of the form [`view_direction_figures_to_py`]
/// makes, with its keys checked. The values are checked where the model is
/// used, by the format's own rules.
fn view_direction_figures_from_py(
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<ViewDirectionTermFigures>> {
    if value.is_none() {
        return Ok(None);
    }
    const WHAT: &str = "colour_model['calibration']['view_direction_term']";
    let d = value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err(format!("{WHAT} must be a dict or None")))?;
    refuse_unknown_keys(d, WHAT, &VIEW_DIRECTION_TERM_KEYS)?;
    Ok(Some(ViewDirectionTermFigures {
        leftover_stops: get_item(d, "leftover_stops")?.extract()?,
        leftover_without_term_stops: get_item(d, "leftover_without_term_stops")?.extract()?,
        coefficient_spread_stops: get_item(d, "coefficient_spread_stops")?.extract()?,
        gain_noise_factor: get_item(d, "gain_noise_factor")?.extract()?,
        min_views: get_item(d, "min_views")?.extract()?,
        point_count: get_item(d, "point_count")?.extract()?,
    }))
}

/// A stored colour test as its Python dict: the `colour_test` object of the
/// file's calibration record, key for key, with `bar` `None` where the test
/// has no bar.
fn colour_test_to_py<'py>(
    py: Python<'py>,
    test: &StoredColourTest,
) -> PyResult<Bound<'py, PyDict>> {
    let t = PyDict::new(py);
    t.set_item("resolution", test.resolution)?;
    t.set_item(
        "noise_floor_variances_levels2",
        test.noise_floor_variances_levels2,
    )?;
    t.set_item("noise_floors_fitted", test.noise_floors_fitted)?;
    t.set_item("bar", test.bar)?;
    t.set_item("min_region_texels", test.min_region_texels)?;
    t.set_item("null_source", test.null_source.name())?;
    t.set_item("null_pair_count", test.null_pair_count)?;
    t.set_item("null_view_count", test.null_view_count)?;
    let o = PyDict::new(py);
    let options = &test.options;
    o.set_item("texel_quantile", options.texel_quantile)?;
    o.set_item("view_quantile", options.view_quantile)?;
    o.set_item("min_null_pairs", options.min_null_pairs)?;
    o.set_item("pair_max_angle_deg", options.pair_max_angle_deg)?;
    o.set_item("pair_max_scale_ratio", options.pair_max_scale_ratio)?;
    let sampler = serde_json::to_value(options.sampler).map_err(value_err)?;
    o.set_item("sampler", serde_to_py(py, &sampler)?)?;
    o.set_item("anisotropic_threshold", options.anisotropic_threshold)?;
    o.set_item("view_direction_term", options.view_direction_term)?;
    t.set_item("options", o)?;
    Ok(t)
}

/// The stored colour test a calibration dict's `colour_test` holds: `None`
/// for `None`, and otherwise a dict of the form [`colour_test_to_py`]
/// makes, with its keys checked. The values are checked where the model is
/// used, by the format's own rules.
fn colour_test_from_py(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<StoredColourTest>> {
    if value.is_none() {
        return Ok(None);
    }
    const WHAT: &str = "colour_model['calibration']['colour_test']";
    let t = value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err(format!("{WHAT} must be a dict or None")))?;
    refuse_unknown_keys(t, WHAT, &COLOUR_TEST_KEYS)?;
    let options_value = get_item(t, "options")?;
    let o = options_value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err(format!("{WHAT}['options'] must be a dict")))?;
    refuse_unknown_keys(o, &format!("{WHAT}['options']"), &COLOUR_TEST_OPTION_KEYS)?;
    let sampler = serde_json::from_value(py_to_serde(py, &get_item(o, "sampler")?)?)
        .map_err(|e| PyValueError::new_err(format!("{WHAT}['options']['sampler']: {e}")))?;
    let name: String = get_item(t, "null_source")?.extract()?;
    let null_source = ColourTestNullSource::from_name(&name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{WHAT}['null_source'] is {name:?}, not one of {:?}",
            ColourTestNullSource::NAMES
        ))
    })?;
    Ok(Some(StoredColourTest {
        resolution: get_item(t, "resolution")?.extract()?,
        noise_floor_variances_levels2: get_item(t, "noise_floor_variances_levels2")?.extract()?,
        noise_floors_fitted: get_item(t, "noise_floors_fitted")?.extract()?,
        // Required, `None` where the test has no bar.
        bar: get_item(t, "bar")?.extract()?,
        min_region_texels: get_item(t, "min_region_texels")?.extract()?,
        null_source,
        null_pair_count: get_item(t, "null_pair_count")?.extract()?,
        null_view_count: get_item(t, "null_view_count")?.extract()?,
        options: StoredColourTestOptions {
            texel_quantile: get_item(o, "texel_quantile")?.extract()?,
            view_quantile: get_item(o, "view_quantile")?.extract()?,
            min_null_pairs: get_item(o, "min_null_pairs")?.extract()?,
            pair_max_angle_deg: get_item(o, "pair_max_angle_deg")?.extract()?,
            pair_max_scale_ratio: get_item(o, "pair_max_scale_ratio")?.extract()?,
            sampler,
            anisotropic_threshold: get_optional_item(o, "anisotropic_threshold")?
                .map(|v| v.extract())
                .transpose()?,
            view_direction_term: get_item(o, "view_direction_term")?.extract()?,
        },
    }))
}

/// The keys of a calibration's `options`.
const OPTION_KEYS: [&str; 7] = [
    "min_observations",
    "min_texels",
    "trim_share",
    "max_rounds",
    "tolerance_stops",
    "sampler",
    "anisotropic_threshold",
];

/// Refuse a key of `dict` that is not one of `keys`, naming it and `what`
/// the dict is. A missing key is the lookup's to report.
fn refuse_unknown_keys(dict: &Bound<'_, PyDict>, what: &str, keys: &[&str]) -> PyResult<()> {
    for key in dict.keys() {
        let known = key
            .extract::<String>()
            .ok()
            .is_some_and(|k| keys.contains(&k.as_str()));
        if !known {
            return Err(PyValueError::new_err(format!(
                "{what} has unexpected key {key:?}; its keys are {keys:?}"
            )));
        }
    }
    Ok(())
}

/// `array` as a numpy array, with its writeable flag cleared where
/// `read_only` asks for it.
fn to_numpy<'py, T: numpy::Element, D: ndarray::Dimension>(
    py: Python<'py>,
    array: ndarray::Array<T, D>,
    read_only: bool,
) -> Bound<'py, numpy::PyArray<T, D>> {
    let array = array.into_pyarray(py);
    if read_only {
        crate::helpers::read_only(array)
    } else {
        array
    }
}

/// Convert a file's colour model into its Python form: arrays the caller
/// owns for `read_sfmr`'s dict, and read-only arrays, `read_only`, for the
/// reconstruction's `colour_model` getter, as every array a reconstruction
/// getter returns is.
pub(crate) fn colour_model_to_py<'py>(
    py: Python<'py>,
    columns: &ColourModelColumns,
    read_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let c = columns;
    d.set_item(
        "image_exposure_offsets",
        to_numpy(py, c.image_exposure_offsets.clone(), read_only),
    )?;
    d.set_item(
        "image_channel_offsets_rgb",
        to_numpy(py, c.image_channel_offsets_rgb.clone(), read_only),
    )?;
    d.set_item(
        "image_status",
        to_numpy(py, c.image_status.clone(), read_only),
    )?;
    d.set_item(
        "image_exposure_offset_standard_errors",
        to_numpy(
            py,
            c.image_exposure_offset_standard_errors.clone(),
            read_only,
        ),
    )?;
    d.set_item(
        "image_channel_offset_standard_errors",
        to_numpy(
            py,
            c.image_channel_offset_standard_errors.clone(),
            read_only,
        ),
    )?;
    d.set_item(
        "camera_vignetting_rgb_r2_r4_r6",
        to_numpy(py, c.camera_vignetting_rgb_r2_r4_r6.clone(), read_only),
    )?;
    d.set_item(
        "camera_vignetting_covered_radii",
        to_numpy(py, c.camera_vignetting_covered_radii.clone(), read_only),
    )?;
    d.set_item(
        "camera_response_q2",
        to_numpy(py, c.camera_response_q2.clone(), read_only),
    )?;
    d.set_item(
        "camera_response_covered_levels",
        to_numpy(py, c.camera_response_covered_levels.clone(), read_only),
    )?;
    d.set_item(
        "camera_response_status",
        to_numpy(py, c.camera_response_status.clone(), read_only),
    )?;
    match &columns.calibration {
        None => d.set_item("calibration", py.None())?,
        Some(record) => {
            let c = PyDict::new(py);
            c.set_item(
                "image_connected_sets",
                to_numpy(
                    py,
                    ndarray::Array1::from_vec(record.image_connected_sets.clone()),
                    read_only,
                ),
            )?;
            c.set_item("point_count", record.point_count)?;
            c.set_item("observation_count", record.observation_count)?;
            c.set_item(
                "held_out_leftover_stops_rgb",
                record.held_out_leftover_stops_rgb,
            )?;
            c.set_item(
                "held_out_leftover_levels_rgb",
                record.held_out_leftover_levels_rgb,
            )?;
            c.set_item(
                "held_out_leftover_common_stops",
                record.held_out_leftover_common_stops,
            )?;
            c.set_item(
                "held_out_leftover_chromatic_stops",
                record.held_out_leftover_chromatic_stops,
            )?;
            c.set_item(
                "held_out_view_spread_common_stops",
                record.held_out_view_spread_common_stops,
            )?;
            c.set_item(
                "held_out_view_spread_chromatic_stops",
                record.held_out_view_spread_chromatic_stops,
            )?;
            c.set_item(
                "held_out_record_variance_ratio_common",
                record.held_out_record_variance_ratio_common,
            )?;
            c.set_item(
                "held_out_record_variance_ratio_chromatic",
                record.held_out_record_variance_ratio_chromatic,
            )?;
            let o = PyDict::new(py);
            let options = &record.options;
            o.set_item("min_observations", options.min_observations)?;
            o.set_item("min_texels", options.min_texels)?;
            o.set_item("trim_share", options.trim_share)?;
            o.set_item("max_rounds", options.max_rounds)?;
            o.set_item("tolerance_stops", options.tolerance_stops)?;
            let sampler = serde_json::to_value(options.sampler).map_err(value_err)?;
            o.set_item("sampler", serde_to_py(py, &sampler)?)?;
            o.set_item("anisotropic_threshold", options.anisotropic_threshold)?;
            c.set_item("options", o)?;
            match &record.colour_test {
                None => c.set_item("colour_test", py.None())?,
                Some(test) => c.set_item("colour_test", colour_test_to_py(py, test)?)?,
            }
            match &record.view_direction_term {
                None => c.set_item("view_direction_term", py.None())?,
                Some(figures) => c.set_item(
                    "view_direction_term",
                    view_direction_figures_to_py(py, figures)?,
                )?,
            }
            d.set_item("calibration", c)?;
        }
    }
    Ok(d)
}

/// The colour model a data dict carries under `"colour_model"`, or `None`
/// for a dict without the key or with `None` there, which is the identity
/// model with no image calibrated. A key the dict does not define is
/// refused here, with `ValueError`, and an array of another rank or dtype
/// with `TypeError`. The shapes and the values are checked where the columns
/// are used, by the format's own rules: the columns are those of the file's
/// image and camera counts, or an identity model of some other counts, which
/// stands for the identity model of the file's.
pub(crate) fn extract_colour_model(
    py: Python<'_>,
    data: &Bound<'_, PyDict>,
) -> PyResult<Option<ColourModelColumns>> {
    match get_optional_item(data, "colour_model")? {
        None => Ok(None),
        Some(value) => colour_model_from_py(py, &value),
    }
}

/// The colour model a Python value holds: `None` for `None`, and otherwise
/// the columns of a dict of the form [`colour_model_to_py`] makes, with the
/// keys and the arrays' ranks and dtypes checked as
/// [`extract_colour_model`] checks them. The shapes and the values are the
/// caller's to check against the reconstruction they are for.
pub(crate) fn colour_model_from_py(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<ColourModelColumns>> {
    if value.is_none() {
        return Ok(None);
    }
    let d = value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("colour_model must be a dict or None"))?;
    refuse_unknown_keys(d, "colour_model", &COLOUR_MODEL_KEYS)?;
    let calibration = match get_optional_item(d, "calibration")? {
        None => None,
        Some(value) => {
            let c = value.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("colour_model['calibration'] must be a dict or None")
            })?;
            refuse_unknown_keys(c, "colour_model['calibration']", &CALIBRATION_KEYS)?;
            let options_value = get_item(c, "options")?;
            let o = options_value.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("colour_model['calibration']['options'] must be a dict")
            })?;
            refuse_unknown_keys(o, "colour_model['calibration']['options']", &OPTION_KEYS)?;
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
                // Required, `None` where the leftover was not measured.
                held_out_leftover_levels_rgb: get_item(c, "held_out_leftover_levels_rgb")?
                    .extract()?,
                held_out_leftover_common_stops: get_item(c, "held_out_leftover_common_stops")?
                    .extract()?,
                held_out_leftover_chromatic_stops: get_item(
                    c,
                    "held_out_leftover_chromatic_stops",
                )?
                .extract()?,
                // Required, `None` where the figure was not measured.
                held_out_view_spread_common_stops: get_item(
                    c,
                    "held_out_view_spread_common_stops",
                )?
                .extract()?,
                held_out_view_spread_chromatic_stops: get_item(
                    c,
                    "held_out_view_spread_chromatic_stops",
                )?
                .extract()?,
                held_out_record_variance_ratio_common: get_item(
                    c,
                    "held_out_record_variance_ratio_common",
                )?
                .extract()?,
                held_out_record_variance_ratio_chromatic: get_item(
                    c,
                    "held_out_record_variance_ratio_chromatic",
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
                // Required, `None` where no colour test is stored.
                colour_test: colour_test_from_py(py, &get_item(c, "colour_test")?)?,
                // Required, `None` where no point has a term.
                view_direction_term: view_direction_figures_from_py(&get_item(
                    c,
                    "view_direction_term",
                )?)?,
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
        image_exposure_offset_standard_errors: extract_array(
            d,
            "image_exposure_offset_standard_errors",
            "a 1D float32 array",
        )?,
        image_channel_offset_standard_errors: extract_array(
            d,
            "image_channel_offset_standard_errors",
            "a 1D float32 array",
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
        camera_response_q2: extract_array(d, "camera_response_q2", "a 1D float32 array")?,
        camera_response_covered_levels: extract_array(
            d,
            "camera_response_covered_levels",
            "a 1D float32 array",
        )?,
        camera_response_status: extract_array(d, "camera_response_status", "a 1D uint8 array")?,
        calibration,
    }))
}

/// The settings of a colour calibration a binding was given, each `None`
/// taking `ColourCalibrationOptions::default()`'s value. Their ranges are
/// checked by the calibration itself, which refuses an option out of range
/// before it reads anything; a sampler name is checked here.
pub(crate) fn calibration_options(
    min_observations: Option<usize>,
    min_texels: Option<usize>,
    trim_share: Option<f32>,
    max_rounds: Option<usize>,
    tolerance_stops: Option<f32>,
    sampler: Option<&str>,
) -> PyResult<ColourCalibrationOptions> {
    let d = ColourCalibrationOptions::default();
    Ok(ColourCalibrationOptions {
        min_observations: min_observations.unwrap_or(d.min_observations),
        min_texels: min_texels.unwrap_or(d.min_texels),
        trim_share: trim_share.unwrap_or(d.trim_share),
        max_rounds: max_rounds.unwrap_or(d.max_rounds),
        tolerance_stops: tolerance_stops.unwrap_or(d.tolerance_stops),
        sampler: match sampler {
            Some(name) => crate::patches::args::parse_sampler(name)?,
            None => d.sampler,
        },
    })
}

/// The dict a joint calibration's report is in Python: what
/// `SfmrReconstruction.calibrate_colour_model` returns beside the new
/// reconstruction.
pub(crate) fn calibration_report_to_py<'py>(
    py: Python<'py>,
    calibration: &ColourCalibration,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let images = calibration.model.images();
    let vignetting = calibration.model.vignetting();
    let response = calibration.model.response();
    d.set_item("state", calibration.state.name())?;
    d.set_item(
        "image_calibrated",
        read_only(ndarray::Array1::from_iter(images.iter().map(|r| r.calibrated)).into_pyarray(py)),
    )?;
    d.set_item(
        "calibrated_image_count",
        images.iter().filter(|r| r.calibrated).count(),
    )?;
    set_per_image(
        &d,
        &calibration.image_connected_sets,
        &calibration.image_observation_counts,
        &calibration.image_record_standard_errors,
    )?;
    d.set_item("point_count", calibration.point_count)?;
    d.set_item("observation_count", calibration.observation_count)?;
    d.set_item("common_texel_count", calibration.common_texel_count)?;
    d.set_item("clipped_texel_count", calibration.clipped_texel_count)?;
    d.set_item(
        "held_out_leftover_stops_rgb",
        calibration.held_out_leftover_stops_rgb,
    )?;
    d.set_item(
        "held_out_leftover_common_stops",
        calibration.held_out_leftover_common_stops,
    )?;
    d.set_item(
        "held_out_leftover_chromatic_stops",
        calibration.held_out_leftover_chromatic_stops,
    )?;
    d.set_item(
        "held_out_view_spread_common_stops",
        calibration.held_out_view_spread_common_stops,
    )?;
    d.set_item(
        "held_out_view_spread_chromatic_stops",
        calibration.held_out_view_spread_chromatic_stops,
    )?;
    d.set_item(
        "held_out_record_variance_ratio_common",
        calibration.held_out_record_variance_ratio_common,
    )?;
    d.set_item(
        "held_out_record_variance_ratio_chromatic",
        calibration.held_out_record_variance_ratio_chromatic,
    )?;
    d.set_item(
        "view_direction_term",
        (calibration.view_direction_term.as_ref())
            .map(|figures| view_direction_figures_to_py(py, figures))
            .transpose()?,
    )?;
    d.set_item(
        "held_out_leftover_levels_rgb",
        calibration.held_out_leftover_levels_rgb,
    )?;
    d.set_item(
        "uncorrected_spread_stops_rgb",
        calibration.uncorrected_spread_stops_rgb,
    )?;
    d.set_item("rounds", calibration.rounds)?;
    d.set_item("converged", calibration.converged)?;
    d.set_item("keep_passes", calibration.keep_passes)?;
    d.set_item("judged_fit_returned", calibration.judged_fit_returned)?;
    d.set_item(
        "camera_keeps_vignetting",
        read_only(
            ndarray::Array1::from_iter(vignetting.iter().map(|v| !v.is_zero())).into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_covered_radii",
        read_only(
            ndarray::Array1::from_iter(vignetting.iter().map(|v| v.covered_radius))
                .into_pyarray(py),
        ),
    )?;
    let per_channel = |values: &[[f32; 3]]| {
        read_only(
            ndarray::Array2::from_shape_fn((values.len(), 3), |(k, c)| values[k][c])
                .into_pyarray(py),
        )
    };
    d.set_item(
        "camera_vignetting_log2_gains_at_covered_radii_rgb",
        per_channel(&calibration.camera_vignetting_log2_gains_at_covered_radii_rgb),
    )?;
    d.set_item(
        "camera_vignetting_standard_errors_stops_rgb",
        per_channel(&calibration.camera_vignetting_standard_errors_stops_rgb),
    )?;
    d.set_item(
        "camera_vignetting_f_values",
        read_only(
            ndarray::Array1::from_vec(calibration.camera_vignetting_f_values.clone())
                .into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_vignetting_p_values",
        read_only(
            ndarray::Array1::from_vec(calibration.camera_vignetting_p_values.clone())
                .into_pyarray(py),
        ),
    )?;
    let reasons = PyList::empty(py);
    for reason in &calibration.camera_vignetting_reasons {
        match *reason {
            None => reasons.append(py.None())?,
            Some(reason) => {
                let r = PyDict::new(py);
                r.set_item("reason", reason.name())?;
                match reason {
                    VignettingNotKeptReason::NoData | VignettingNotKeptReason::NotConverged => {}
                    VignettingNotKeptReason::NotDetermined {
                        f,
                        p,
                        max_p,
                        standard_errors_stops_rgb,
                    } => {
                        r.set_item("f", f)?;
                        r.set_item("p", p)?;
                        r.set_item("max_p", max_p)?;
                        r.set_item("standard_errors_stops_rgb", standard_errors_stops_rgb)?;
                    }
                }
                reasons.append(r)?;
            }
        }
    }
    d.set_item("camera_vignetting_reasons", reasons)?;
    d.set_item(
        "camera_response_coefficients",
        read_only(
            ndarray::Array1::from_iter(response.iter().map(|r| r.coefficient)).into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_response_covered_levels",
        read_only(
            ndarray::Array1::from_iter(response.iter().map(|r| r.covered_level)).into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_response_log2_gains_at_covered_levels",
        read_only(
            ndarray::Array1::from_iter(response.iter().map(|r| r.log2_gain(r.covered_level)))
                .into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_response_calibrated",
        read_only(
            ndarray::Array1::from_iter(response.iter().map(|r| r.calibrated)).into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_response_coefficient_standard_errors",
        read_only(
            ndarray::Array1::from_vec(
                calibration
                    .camera_response_coefficient_standard_errors
                    .clone(),
            )
            .into_pyarray(py),
        ),
    )?;
    d.set_item(
        "camera_response_z_values",
        read_only(
            ndarray::Array1::from_vec(calibration.camera_response_z_values.clone())
                .into_pyarray(py),
        ),
    )?;
    let reasons = PyList::empty(py);
    for reason in &calibration.camera_response_reasons {
        match *reason {
            None => reasons.append(py.None())?,
            Some(reason) => {
                let r = PyDict::new(py);
                r.set_item("reason", reason.name())?;
                match reason {
                    UncalibratedResponseReason::NoData
                    | UncalibratedResponseReason::NotConverged
                    | UncalibratedResponseReason::NotIncreasing => {}
                    UncalibratedResponseReason::NotBetter {
                        levels_without,
                        levels_with,
                    } => {
                        r.set_item("levels_without", levels_without)?;
                        r.set_item("levels_with", levels_with)?;
                    }
                    UncalibratedResponseReason::NotDetermined {
                        z,
                        min_z,
                        coefficient_standard_error,
                    } => {
                        r.set_item("z", z)?;
                        r.set_item("min_z", min_z)?;
                        r.set_item("coefficient_standard_error", coefficient_standard_error)?;
                    }
                }
                reasons.append(r)?;
            }
        }
    }
    d.set_item("camera_response_reasons", reasons)?;
    Ok(d)
}

/// The dict the report of a calibration of the images not calibrated is in
/// Python: what `SfmrReconstruction.calibrate_uncalibrated_images` returns
/// beside the new reconstruction.
pub(crate) fn uncalibrated_report_to_py<'py>(
    py: Python<'py>,
    calibration: &UncalibratedImageCalibration,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let outcomes = &calibration.image_outcomes;
    d.set_item(
        "image_outcomes",
        PyList::new(py, outcomes.iter().map(|o| o.name()))?,
    )?;
    for (key, outcome) in [
        (
            "already_calibrated",
            ImageCalibrationOutcome::AlreadyCalibrated,
        ),
        ("newly_calibrated", ImageCalibrationOutcome::NewlyCalibrated),
        ("not_calibrated", ImageCalibrationOutcome::NotCalibrated),
    ] {
        d.set_item(key, outcomes.iter().filter(|&&o| o == outcome).count())?;
    }
    let reasons = PyList::empty(py);
    for reason in &calibration.not_calibrated_reasons {
        match reason {
            None => reasons.append(py.None())?,
            Some(reason) => {
                let r = PyDict::new(py);
                r.set_item("reason", reason.name())?;
                if let UncalibratedImageReason::StandardError {
                    part,
                    standard_error_stops,
                    held_out_leftover_stops,
                } = *reason
                {
                    r.set_item("part", part.name())?;
                    r.set_item("standard_error_stops", standard_error_stops)?;
                    r.set_item("held_out_leftover_stops", held_out_leftover_stops)?;
                }
                reasons.append(r)?;
            }
        }
    }
    d.set_item("not_calibrated_reasons", reasons)?;
    set_per_image(
        &d,
        &calibration.image_connected_sets,
        &calibration.image_observation_counts,
        &calibration.image_record_standard_errors,
    )?;
    d.set_item("point_count", calibration.point_count)?;
    d.set_item("observation_count", calibration.observation_count)?;
    d.set_item("common_texel_count", calibration.common_texel_count)?;
    d.set_item("clipped_texel_count", calibration.clipped_texel_count)?;
    d.set_item(
        "held_out_leftover_common_stops",
        calibration.held_out_leftover_common_stops,
    )?;
    d.set_item(
        "held_out_leftover_chromatic_stops",
        calibration.held_out_leftover_chromatic_stops,
    )?;
    Ok(d)
}

/// The four per-image columns both reports carry, as read-only arrays.
fn set_per_image(
    d: &Bound<'_, PyDict>,
    connected_sets: &[u32],
    observation_counts: &[u32],
    standard_errors: &[ImageRecordStandardErrors],
) -> PyResult<()> {
    let py = d.py();
    d.set_item(
        "image_connected_sets",
        read_only(ndarray::Array1::from_vec(connected_sets.to_vec()).into_pyarray(py)),
    )?;
    d.set_item(
        "image_observation_counts",
        read_only(ndarray::Array1::from_vec(observation_counts.to_vec()).into_pyarray(py)),
    )?;
    for (key, part) in [
        (
            "image_exposure_offset_standard_errors_stops",
            (|e| e.exposure_offset_stops) as fn(&ImageRecordStandardErrors) -> f32,
        ),
        ("image_channel_offset_standard_errors_stops", |e| {
            e.channel_offset_stops
        }),
    ] {
        d.set_item(
            key,
            read_only(
                ndarray::Array1::from_iter(standard_errors.iter().map(part)).into_pyarray(py),
            ),
        )?;
    }
    Ok(())
}
