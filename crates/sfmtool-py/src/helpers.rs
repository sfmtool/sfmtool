// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared helper functions for Python ↔ Rust conversions.

use numpy::ndarray::Dimension;
use numpy::{Element, PyArray, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use sfmtool_core::camera::PhotographReadError;
use sfmtool_sfmr_format::{FramesMetadata, RigFrameData, RigsMetadata, SfmrCamera};

use crate::PyCameraIntrinsics;

/// A Python `ValueError` carrying `e`'s message, for `.map_err(value_err)` on
/// a core error that is a property of the caller's input.
pub(crate) fn value_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// An array's `width` and `height`, given for the argument `name`, as the
/// `u32`s the core takes; a `ValueError` for a side that is no `u32`, which a
/// cast would wrap to another size.
pub(crate) fn u32_size(name: &str, width: usize, height: usize) -> PyResult<(u32, u32)> {
    match (u32::try_from(width), u32::try_from(height)) {
        (Ok(width), Ok(height)) => Ok((width, height)),
        _ => Err(value_err(format!(
            "{name} is {width} x {height}, larger than a u32 side"
        ))),
    }
}

/// How deep [`py_to_json`] follows nested containers, more than any settings
/// nest and few enough that a container that holds itself is refused rather
/// than followed off the stack.
const MAX_JSON_DEPTH: usize = 32;

/// `value`, a Python settings value called `name` in a refusal, as JSON:
/// `None`, a `bool`, an `int`, a `float`, a `str`, a `list` or `tuple`, a
/// `dict` with `str` keys, and a numpy scalar or array through its `tolist`.
///
/// A non-finite float is the string `sfmtool-params` writes it as, `"inf"`,
/// `"-inf"` or `"nan"`, since JSON has no number for it.
///
/// # Errors
///
/// A `TypeError` naming the path of a value of another type or a key that is
/// no string, and a `ValueError` for an `int` past 64 bits or containers
/// nested more than [`MAX_JSON_DEPTH`] deep.
pub(crate) fn py_to_json(value: &Bound<'_, PyAny>, name: &str) -> PyResult<serde_json::Value> {
    fn convert(value: &Bound<'_, PyAny>, path: &str, depth: usize) -> PyResult<serde_json::Value> {
        use pyo3::exceptions::PyTypeError;
        use serde_json::Value;
        if depth > MAX_JSON_DEPTH {
            return Err(value_err(format!(
                "`{path}` nests more than {MAX_JSON_DEPTH} levels deep"
            )));
        }
        if value.is_none() {
            return Ok(Value::Null);
        }
        if value.is_instance_of::<PyBool>() {
            return Ok(Value::Bool(value.extract()?));
        }
        if value.is_instance_of::<PyInt>() {
            return match (value.extract::<i64>(), value.extract::<u64>()) {
                (Ok(i), _) => Ok(i.into()),
                (_, Ok(u)) => Ok(u.into()),
                _ => Err(value_err(format!("`{path}`: {value} is past 64 bits"))),
            };
        }
        if value.is_instance_of::<PyFloat>() {
            let x: f64 = value.extract()?;
            return Ok(match serde_json::Number::from_f64(x) {
                Some(number) => Value::Number(number),
                None if x.is_nan() => "nan".into(),
                None if x > 0.0 => "inf".into(),
                None => "-inf".into(),
            });
        }
        if value.is_instance_of::<PyString>() {
            return Ok(Value::String(value.extract()?));
        }
        if let Ok(dict) = value.cast::<PyDict>() {
            let mut object = serde_json::Map::new();
            // A copy, since `tolist` below is Python code that can change the
            // dict, and PyO3's iterator panics on a dict that changed.
            for (key, item) in dict.copy()?.iter() {
                if !key.is_instance_of::<PyString>() {
                    return Err(PyTypeError::new_err(format!(
                        "`{path}` has the key {}, and a key is a str",
                        key.repr()?
                    )));
                }
                let key: String = key.extract()?;
                let item = convert(&item, &format!("{path}.{key}"), depth + 1)?;
                object.insert(key, item);
            }
            return Ok(Value::Object(object));
        }
        if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            // The elements as they are before `tolist` can add to the list.
            let elements = value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let mut items = Vec::new();
            for (i, item) in elements.iter().enumerate() {
                items.push(convert(item, &format!("{path}[{i}]"), depth + 1)?);
            }
            return Ok(Value::Array(items));
        }
        // A numpy scalar or array: its Python scalar, or nested lists.
        if value.hasattr("tolist")? {
            return convert(&value.call_method0("tolist")?, path, depth + 1);
        }
        Err(PyTypeError::new_err(format!(
            "`{path}` is a {}, which is no settings value",
            value.get_type().name()?
        )))
    }
    convert(value, name, 0)
}

/// An error a kernel that reads photographs returns, with the read that
/// failed where that is why it stopped, and whether its `Progress` was
/// cancelled.
///
/// Both methods are required, so an error type added to [`kernel_err`] states
/// how it reports a cancel rather than inheriting "never".
pub(crate) trait PhotographFailure {
    /// The read of a photograph that failed, where that is the error. `None`
    /// for a cancelled read, which [`cancelled`](Self::cancelled) reports.
    fn photograph(&self) -> Option<&PhotographReadError>;

    /// Whether the kernel stopped because its `Progress` was cancelled, in
    /// any of the ways the error can say so: its own `Cancelled` variant, a
    /// [`PhotographReadError::Cancelled`] read, or a wrapped error that was
    /// cancelled.
    fn cancelled(&self) -> bool;
}

impl PhotographFailure for PhotographReadError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        (*self != PhotographReadError::Cancelled).then_some(self)
    }

    fn cancelled(&self) -> bool {
        *self == PhotographReadError::Cancelled
    }
}

/// [`PhotographFailure`] for core error enums, one row per type naming each
/// way it reports a cancel or a failed read:
///
/// - `cancelled`: its own `Cancelled` variant, or none;
/// - `photograph`: its variant holding a [`PhotographReadError`], or none; a
///   cancelled read there is a cancel, any other a failed read;
/// - `wraps`: its variants holding another error of this trait, whose cancel
///   or failed read is the outer error's.
macro_rules! photograph_failure {
    ($(
        $error:ty {
            cancelled: [$($cancel:ident)?],
            photograph: [$($photo:ident)?],
            wraps: [$($wrap:ident),*] $(,)?
        }
    ),* $(,)?) => {$(
        impl PhotographFailure for $error {
            fn photograph(&self) -> Option<&PhotographReadError> {
                $(if let Self::$photo(e) = self {
                    return e.photograph();
                })?
                $(if let Self::$wrap(e) = self {
                    return e.photograph();
                })*
                None
            }

            fn cancelled(&self) -> bool {
                $(if let Self::$cancel = self {
                    return true;
                })?
                $(if let Self::$photo(e) = self {
                    return e.cancelled();
                })?
                $(if let Self::$wrap(e) = self {
                    return e.cancelled();
                })*
                false
            }
        }
    )*};
}

photograph_failure! {
    sfmtool_core::bench::DepthLayerError {
        cancelled: [], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::EvaluateError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::FitError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::geometry_search::GeometrySearchError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::SearchError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::ExpandTrackViewsError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::FarFieldError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::FillSurfaceGapsError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [BadMaskedPlaneOption],
    },
    sfmtool_core::bench::NearbyTracksError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [Layers],
    },
    sfmtool_core::bench::PatchCoverError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::PatchReadError {
        cancelled: [], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::refine_normals::RefineNormalsError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [BadOption],
    },
    sfmtool_core::bench::refit_points::RefitPointsError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::track_at_pixel::TrackAtPixelError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::patch::keypoint_localize::LocalizeError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::reconstruction::add_image_to_tracks::AddImageToTracksError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::reconstruction::colour_model::ColourCalibrationError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::reconstruction::inconsistent_colour::ClearInconsistentColourError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::reconstruction::inconsistent_colour::ColourResidualError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::patch::spawn::SpawnError {
        cancelled: [], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::patch::cloud::PatchCloudError {
        cancelled: [Cancelled], photograph: [], wraps: [],
    },
    sfmtool_core::patch::stored_bitmap::CloudRenderError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::bench::normal::NormalError {
        cancelled: [Cancelled], photograph: [Photograph], wraps: [Evaluate],
    },
    sfmtool_core::features::optical_flow::OpticalFlowError {
        cancelled: [Cancelled], photograph: [], wraps: [],
    },
    sfmtool_core::patch::PatchKernelError {
        cancelled: [], photograph: [Photograph], wraps: [],
    },
    sfmtool_core::spherical::photometric_ransac::RansacPhotometricError {
        cancelled: [Cancelled], photograph: [], wraps: [],
    },
    sfmtool_core::spherical::consensus_atlas::ConsensusAtlasBatchError {
        cancelled: [Cancelled], photograph: [], wraps: [],
    },
    sfmtool_core::spherical::per_tile_source_stack::BuildError {
        cancelled: [Cancelled], photograph: [], wraps: [],
    },
    sfmtool_core::bench::StageError {
        cancelled: [], photograph: [], wraps: [Fit],
    },
    // Every op's own cancel converts to `Cancelled`, so `wraps` names the ops
    // that read photographs.
    sfmtool_ops::OpError {
        cancelled: [Cancelled], photograph: [],
        wraps: [Normal, RefineNormals, ExpandTrackViews],
    },
}

/// A kernel's error as Python raises it: a run its `Progress` cancelled is an
/// `InterruptedError`; a photograph that could not be read is a
/// `RuntimeError` carrying `e`'s message, which names the photograph, or says
/// it is one in memory and carries the read's message; any other error is the
/// caller's input, a `ValueError` carrying its message.
pub(crate) fn kernel_err<E: std::fmt::Display + PhotographFailure>(e: E) -> PyErr {
    if e.cancelled() {
        return pyo3::exceptions::PyInterruptedError::new_err(e.to_string());
    }
    match e.photograph() {
        Some(_) => pyo3::exceptions::PyRuntimeError::new_err(e.to_string()),
        None => value_err(e),
    }
}

/// A Python `OSError` (`PyIOError`) carrying `e`'s message, for
/// `.map_err(os_err)` on a failed read or write.
pub(crate) fn os_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyIOError::new_err(e.to_string())
}

/// `array` with numpy's writeable flag cleared, so a write from Python raises
/// and a caller that wants to edit takes `.copy()`.
///
/// For an array that more than one Python caller is handed, either because the
/// binding keeps it and returns the same object again, or because it is a view
/// of Rust-owned data. The flag is cleared through numpy's own `setflags`
/// rather than through `numpy`'s borrow tracking, which would refuse a second
/// thread taking a view of the same block at the same moment.
pub(crate) fn read_only<'py, T: Element, D: Dimension>(
    array: Bound<'py, PyArray<T, D>>,
) -> Bound<'py, PyArray<T, D>> {
    let kwargs = PyDict::new(array.py());
    kwargs
        .set_item("write", false)
        .expect("setting a bool item on a fresh dict cannot fail");
    array
        .call_method("setflags", (), Some(&kwargs))
        .expect("numpy can always clear the writeable flag");
    array
}

/// Serialize a serde-compatible value to a Python object via JSON round-trip.
pub(crate) fn serde_to_py<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<Py<PyAny>> {
    let json_str = serde_json::to_string(value).map_err(value_err)?;
    let json_mod = py.import("json")?;
    Ok(json_mod.call_method1("loads", (json_str,))?.into())
}

/// Deserialize a Python dict/list to a serde-compatible type via JSON round-trip.
pub(crate) fn py_to_serde<T: serde::de::DeserializeOwned>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<T> {
    let json_mod = py.import("json")?;
    let json_str: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&json_str).map_err(value_err)
}

/// Get a required key from a Python dict, raising KeyError if missing.
pub(crate) fn get_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_string()))
}

/// Get an optional key: `Some` only when the key is present and not `None`,
/// so a missing key and an explicit `None` are treated alike.
pub(crate) fn get_optional_item<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(match dict.get_item(key)? {
        Some(v) if !v.is_none() => Some(v),
        _ => None,
    })
}

/// Refuse the keys of `dict` that are not among `keys` with a `ValueError`
/// naming them, `what` the dict is and `keys`. A missing key is the lookup's to
/// report.
pub(crate) fn refuse_unknown_keys(
    dict: &Bound<'_, PyDict>,
    what: &str,
    keys: &[&str],
) -> PyResult<()> {
    let unknown: Vec<String> = dict
        .keys()
        .iter()
        .filter(|key| {
            !key.extract::<String>()
                .is_ok_and(|k| keys.contains(&k.as_str()))
        })
        .map(|key| format!("{key:?}"))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    let noun = if unknown.len() == 1 { "key" } else { "keys" };
    Err(value_err(format!(
        "{what} has unexpected {noun} {}; its keys are {keys:?}",
        unknown.join(", ")
    )))
}

/// The keys a dict that [`py_to_serde`] reads into a struct may hold: the
/// struct's fields, which `serde` reads while it skips any other key.
pub(crate) struct DictKeys {
    /// The dict's own keys.
    pub(crate) keys: &'static [&'static str],
    /// The keys whose value is itself such a dict, or a list of them, with the
    /// keys of that dict. A key not named here has a value with keys of its
    /// own choosing, or none.
    pub(crate) nested: &'static [(&'static str, &'static DictKeys)],
}

/// [`refuse_unknown_keys`] of `value` and of every dict in it that `keys`
/// describes. A value that is no dict is left for [`py_to_serde`] to report.
pub(crate) fn refuse_unknown_nested_keys(
    value: &Bound<'_, PyAny>,
    what: &str,
    keys: &DictKeys,
) -> PyResult<()> {
    let Ok(dict) = value.cast::<PyDict>() else {
        return Ok(());
    };
    refuse_unknown_keys(dict, what, keys.keys)?;
    for (key, inner) in keys.nested {
        let Some(value) = dict.get_item(key)? else {
            continue;
        };
        let what = format!("{what}['{key}']");
        if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            for (i, item) in value.try_iter()?.enumerate() {
                refuse_unknown_nested_keys(&item?, &format!("{what}[{i}]"), inner)?;
            }
        } else {
            refuse_unknown_nested_keys(&value, &what, inner)?;
        }
    }
    Ok(())
}

/// Convert `Vec<[u8; 16]>` to a Python `list[bytes]` of 16-byte elements.
pub(crate) fn u128_bytes_to_py<'py>(
    py: Python<'py>,
    values: &[[u8; 16]],
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, values.iter().map(|v| PyBytes::new(py, v)))
}

/// Convert a Python `list[bytes]` of 16-byte elements to `Vec<[u8; 16]>`.
pub(crate) fn py_to_u128_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[u8; 16]>> {
    let list: Vec<Vec<u8>> = obj.extract()?;
    list.iter()
        .enumerate()
        .map(|(i, v)| {
            if v.len() != 16 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Element at index {i} has length {}, expected 16",
                    v.len()
                )));
            }
            let mut arr = [0u8; 16];
            arr.copy_from_slice(v);
            Ok(arr)
        })
        .collect()
}

/// The numpy dtype name (`"float64"`, `"uint8"`, …) of an array-like object.
///
/// Reads `obj.dtype.name`. The single shared spelling of the
/// `getattr("dtype").getattr("name")` chain that the array-taking bindings use
/// both to dispatch on precision (propagate the error) and to name the offending
/// dtype in a `TypeError` (callers `unwrap_or_else` to a placeholder for the
/// latter), so the diagnostics stay consistent.
pub(crate) fn dtype_name(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    obj.getattr("dtype")?.getattr("name")?.extract()
}

/// The qualified name of `value`'s type, for an error message.
pub(crate) fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .qualname()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

/// The required `labels` column of `dict`, a list of `str`. `section` is the
/// dict's place for the error message, such as `measurements['distance']`.
///
/// Raises `KeyError` where it is missing, `TypeError` for a value that is not
/// a list or an item that is not a `str`, and `ValueError` for a `str` that is
/// not Unicode text because it holds a surrogate. The rest of the rule for a
/// label is the format crate's, `sfmtool_sfmr_format::validate_stored_label`.
pub(crate) fn extract_labels(dict: &Bound<'_, PyDict>, section: &str) -> PyResult<Vec<String>> {
    let value = get_item(dict, "labels")?;
    let list = value.cast::<PyList>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{section}['labels'] must be a list of str, got {}",
            type_name(&value)
        ))
    })?;
    list.iter()
        .enumerate()
        .map(|(i, item)| {
            let text = item.cast::<PyString>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "{section}['labels'][{i}] must be str, got {}",
                    type_name(&item)
                ))
            })?;
            text.extract().map_err(|_| {
                value_err(format!(
                    "{section}['labels'][{i}] holds a surrogate, which is not Unicode text"
                ))
            })
        })
        .collect()
}

/// Extract a cameras list from Python as `Vec<SfmrCamera>`.
///
/// Accepts `list[CameraIntrinsics]` (typed Rust objects).
pub(crate) fn extract_cameras_as_sfmr(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SfmrCamera>> {
    let list = obj
        .cast::<PyList>()
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err("cameras must be a list"))?;

    let mut cameras = Vec::with_capacity(list.len());
    for item in list.iter() {
        let py_cam: PyCameraIntrinsics = item.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "cameras list must contain CameraIntrinsics objects",
            )
        })?;
        // A camera entry is a lens several images share, and has no place for
        // one image's rolling-shutter rates.
        if py_cam.inner.rolling_shutter.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a camera of the cameras list carries a rolling shutter, which belongs to one \
                 image's intrinsics and has no place in a camera entry",
            ));
        }
        cameras.push(SfmrCamera::from(&py_cam.inner));
    }
    Ok(cameras)
}

/// Convert optional `RigFrameData` to a Python dict, or `None`.
pub(crate) fn rig_frame_data_to_py(py: Python<'_>, rf: &RigFrameData) -> PyResult<Py<PyAny>> {
    use numpy::IntoPyArray;

    let dict = PyDict::new(py);
    dict.set_item("rigs_metadata", serde_to_py(py, &rf.rigs_metadata)?)?;
    dict.set_item(
        "sensor_camera_indexes",
        rf.sensor_camera_indexes.clone().into_pyarray(py),
    )?;
    dict.set_item(
        "sensor_quaternions_wxyz",
        rf.sensor_quaternions_wxyz.clone().into_pyarray(py),
    )?;
    dict.set_item(
        "sensor_translations_xyz",
        rf.sensor_translations_xyz.clone().into_pyarray(py),
    )?;
    dict.set_item("frames_metadata", serde_to_py(py, &rf.frames_metadata)?)?;
    dict.set_item("rig_indexes", rf.rig_indexes.clone().into_pyarray(py))?;
    dict.set_item(
        "image_sensor_indexes",
        rf.image_sensor_indexes.clone().into_pyarray(py),
    )?;
    dict.set_item(
        "image_frame_indexes",
        rf.image_frame_indexes.clone().into_pyarray(py),
    )?;
    Ok(dict.into())
}

/// The keys of a `rig_frame_data` dict, as [`rig_frame_data_to_py`] makes it,
/// and of the metadata dicts in it.
const RIG_FRAME_DATA_KEYS: DictKeys = DictKeys {
    keys: &[
        "rigs_metadata",
        "sensor_camera_indexes",
        "sensor_quaternions_wxyz",
        "sensor_translations_xyz",
        "frames_metadata",
        "rig_indexes",
        "image_sensor_indexes",
        "image_frame_indexes",
    ],
    nested: &[
        (
            "rigs_metadata",
            &DictKeys {
                keys: &["rig_count", "sensor_count", "rigs"],
                nested: &[(
                    "rigs",
                    &DictKeys {
                        keys: &[
                            "name",
                            "sensor_count",
                            "sensor_offset",
                            "ref_sensor_name",
                            "sensor_names",
                        ],
                        nested: &[],
                    },
                )],
            },
        ),
        (
            "frames_metadata",
            &DictKeys {
                keys: &["frame_count"],
                nested: &[],
            },
        ),
    ],
};

/// Extract optional rig/frame data from a Python dict.
///
/// Returns `None` if the dict does not contain `"rig_frame_data"` or it is `None`.
/// A key of it, or of a metadata dict in it, that is not one of
/// [`RIG_FRAME_DATA_KEYS`] is a `ValueError`.
pub(crate) fn extract_rig_frame_data(
    py: Python<'_>,
    data: &Bound<'_, PyDict>,
) -> PyResult<Option<RigFrameData>> {
    let rf_obj = match data.get_item("rig_frame_data")? {
        Some(obj) if !obj.is_none() => obj,
        _ => return Ok(None),
    };
    let rf_dict = rf_obj
        .cast::<PyDict>()
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err("rig_frame_data must be a dict"))?;
    refuse_unknown_nested_keys(&rf_obj, "rig_frame_data", &RIG_FRAME_DATA_KEYS)?;

    let rigs_metadata: RigsMetadata = py_to_serde(py, &get_item(rf_dict, "rigs_metadata")?)?;

    let sensor_camera_indexes: PyReadonlyArray1<u32> =
        get_item(rf_dict, "sensor_camera_indexes")?.extract()?;
    let sensor_quaternions_wxyz: numpy::PyReadonlyArray2<f64> =
        get_item(rf_dict, "sensor_quaternions_wxyz")?.extract()?;
    let sensor_translations_xyz: numpy::PyReadonlyArray2<f64> =
        get_item(rf_dict, "sensor_translations_xyz")?.extract()?;

    let frames_metadata: FramesMetadata = py_to_serde(py, &get_item(rf_dict, "frames_metadata")?)?;

    let rig_indexes: PyReadonlyArray1<u32> = get_item(rf_dict, "rig_indexes")?.extract()?;
    let image_sensor_indexes: PyReadonlyArray1<u32> =
        get_item(rf_dict, "image_sensor_indexes")?.extract()?;
    let image_frame_indexes: PyReadonlyArray1<u32> =
        get_item(rf_dict, "image_frame_indexes")?.extract()?;

    Ok(Some(RigFrameData {
        rigs_metadata,
        sensor_camera_indexes: sensor_camera_indexes
            .as_array()
            .as_standard_layout()
            .into_owned(),
        sensor_quaternions_wxyz: sensor_quaternions_wxyz
            .as_array()
            .as_standard_layout()
            .into_owned(),
        sensor_translations_xyz: sensor_translations_xyz
            .as_array()
            .as_standard_layout()
            .into_owned(),
        frames_metadata,
        rig_indexes: rig_indexes.as_array().as_standard_layout().into_owned(),
        image_sensor_indexes: image_sensor_indexes
            .as_array()
            .as_standard_layout()
            .into_owned(),
        image_frame_indexes: image_frame_indexes
            .as_array()
            .as_standard_layout()
            .into_owned(),
    }))
}

/// Extract an optional (3,3) float64 matrix from a dict, returning row-major [f64; 9].
///
/// A matrix of another shape is a `ValueError` naming `key`.
pub(crate) fn extract_optional_3x3_matrix(
    dict: &Bound<'_, PyDict>,
    key: &str,
) -> PyResult<Option<[f64; 9]>> {
    if let Some(obj) = dict.get_item(key)? {
        let arr: numpy::PyReadonlyArray2<f64> = obj.extract()?;
        Ok(Some(matrix_3x3(&arr, key)?))
    } else {
        Ok(None)
    }
}

/// The entries of a (3,3) array in row-major order, or a `ValueError` naming
/// `name` when the array has another shape.
pub(crate) fn matrix_3x3(arr: &numpy::PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<[f64; 9]> {
    let shape = arr.shape();
    if shape != [3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape (3, 3), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    Ok(std::array::from_fn(|i| arr.as_array()[[i / 3, i % 3]]))
}

/// The rows of an `(n, W)` array as fixed arrays, or a `ValueError` naming
/// `name` when its second dimension is not `W`. The array may have any
/// memory layout.
pub(crate) fn fixed_rows<T: Element + Copy, const W: usize>(
    arr: &numpy::PyReadonlyArray2<'_, T>,
    name: &str,
) -> PyResult<Vec<[T; W]>> {
    if arr.shape()[1] != W {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape (n, {W}), got (n, {})",
            arr.shape()[1]
        )));
    }
    let flat = to_contiguous!(arr);
    Ok(flat.as_chunks::<W>().0.to_vec())
}

/// The `N` entries of a 1-D array, or a `ValueError` naming `name` when it
/// has another length. The array may have any memory layout.
pub(crate) fn fixed_vector<T: Element + Copy, const N: usize>(
    arr: &PyReadonlyArray1<'_, T>,
    name: &str,
) -> PyResult<[T; N]> {
    let view = arr.as_array();
    if view.len() != N {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape ({N},), got ({},)",
            view.len()
        )));
    }
    Ok(std::array::from_fn(|i| view[i]))
}

/// Install a child PyO3 submodule on `parent`.
///
/// `public_name` is the `__name__` the binding objects expose to Python
/// introspection (tracebacks, IPython `?`, Sphinx, `pickle.dumps`,
/// `inspect.getmodule`). The last `.`-segment of `public_name` becomes the
/// attribute on `parent` (so `public_name = "sfmtool.fileio"` makes
/// `parent.fileio = child`).
///
/// Wires up the three things every PyO3 submodule needs:
/// 1. `__name__ == public_name`, set at creation so every function and class
///    registered on the child reports `__module__ == public_name` rather
///    than the bare attribute name. The Python introspection name is
///    independent of the actual dotted import path.
/// 2. An entry in `sys.modules` keyed at the real import path
///    (`parent.__name__ + "." + attr`), populated before `register` runs so
///    any class registration that introspects its own module sees the
///    canonical instance and so `from <real_path> import X` resolves
///    without a prior `import <real_path>`.
/// 3. Attachment to `parent` as a regular attribute via `add_submodule`.
pub(crate) fn install_submodule(
    parent: &Bound<'_, PyModule>,
    public_name: &str,
    register: impl FnOnce(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = parent.py();
    let attr = match public_name.rsplit_once('.') {
        Some((_, last)) => last,
        None => public_name,
    };
    let parent_name: String = parent.name()?.extract()?;
    let sys_modules_key = format!("{parent_name}.{attr}");

    let child = PyModule::new(py, public_name)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(&sys_modules_key, &child)?;
    register(&child)?;
    parent.add_submodule(&child)
}
