// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared helper functions for Python ↔ Rust conversions.

use numpy::ndarray::Dimension;
use numpy::{Element, PyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use sfmtool_core::camera::PhotographReadError;
use sfmtool_sfmr_format::{FramesMetadata, RigFrameData, RigsMetadata, SfmrCamera};

use crate::PyCameraIntrinsics;

/// A Python `ValueError` carrying `e`'s message, for `.map_err(value_err)` on
/// a core error that is a property of the caller's input.
pub(crate) fn value_err(e: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// An error a kernel that reads photographs returns, with the read that
/// failed where that is why it stopped.
pub(crate) trait PhotographFailure {
    /// The read of a photograph that failed, where that is the error.
    fn photograph(&self) -> Option<&PhotographReadError>;

    /// Whether the kernel stopped because its `Progress` was cancelled.
    fn cancelled(&self) -> bool {
        false
    }
}

impl PhotographFailure for PhotographReadError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        (*self != PhotographReadError::Cancelled).then_some(self)
    }

    fn cancelled(&self) -> bool {
        *self == PhotographReadError::Cancelled
    }
}

/// [`PhotographFailure`] for error enums whose `Photograph` variant holds the
/// read that failed.
macro_rules! photograph_variant {
    ($($error:ty),* $(,)?) => {$(
        impl PhotographFailure for $error {
            fn photograph(&self) -> Option<&PhotographReadError> {
                match self {
                    Self::Photograph(e) => Some(e),
                    _ => None,
                }
            }
        }
    )*};
}

photograph_variant!(
    sfmtool_core::bench::DepthLayerError,
    sfmtool_core::bench::EvaluateError,
    sfmtool_core::bench::FitError,
    sfmtool_core::bench::geometry_search::GeometrySearchError,
    sfmtool_core::bench::FarFieldError,
    sfmtool_core::bench::FillSurfaceGapsError,
    sfmtool_core::bench::NearbyTracksError,
    sfmtool_core::bench::PatchReadError,
    sfmtool_core::bench::refine_normals::RefineNormalsError,
    sfmtool_core::bench::refit_points::RefitPointsError,
    sfmtool_core::bench::track_at_pixel::TrackAtPixelError,
    sfmtool_core::patch::keypoint_localize::LocalizeError,
    sfmtool_core::reconstruction::add_image_to_tracks::AddImageToTracksError,
);

impl PhotographFailure for sfmtool_core::patch::spawn::SpawnError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        match self {
            Self::Photograph(e) => e.photograph(),
            _ => None,
        }
    }

    fn cancelled(&self) -> bool {
        matches!(self, Self::Photograph(PhotographReadError::Cancelled))
    }
}

impl PhotographFailure for sfmtool_core::patch::cloud::PatchCloudError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        None
    }

    fn cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

impl PhotographFailure for sfmtool_core::patch::stored_bitmap::CloudRenderError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        match self {
            Self::Photograph(e) => e.photograph(),
            _ => None,
        }
    }

    fn cancelled(&self) -> bool {
        matches!(
            self,
            Self::Cancelled | Self::Photograph(PhotographReadError::Cancelled)
        )
    }
}

impl PhotographFailure for sfmtool_core::bench::normal::NormalError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        match self {
            Self::Photograph(e) => Some(e),
            Self::Evaluate(e) => e.photograph(),
            _ => None,
        }
    }

    fn cancelled(&self) -> bool {
        matches!(
            self,
            Self::Cancelled | Self::Photograph(PhotographReadError::Cancelled)
        )
    }
}

impl PhotographFailure for sfmtool_core::bench::StageError {
    fn photograph(&self) -> Option<&PhotographReadError> {
        match self {
            Self::Fit(e) => e.photograph(),
            _ => None,
        }
    }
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

/// Extract optional rig/frame data from a Python dict.
///
/// Returns `None` if the dict does not contain `"rig_frame_data"` or it is `None`.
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
pub(crate) fn extract_optional_3x3_matrix(
    dict: &Bound<'_, PyDict>,
    key: &str,
) -> PyResult<Option<[f64; 9]>> {
    if let Some(obj) = dict.get_item(key)? {
        let arr: numpy::PyReadonlyArray2<f64> = obj.extract()?;
        let view = arr.as_array();
        let mut out = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] = view[[r, c]];
            }
        }
        Ok(Some(out))
    } else {
        Ok(None)
    }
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
