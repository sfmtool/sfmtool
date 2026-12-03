// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.save_patch` and `SfmrReconstruction.load_patch`: one
//! point's patch written to a `.sfmr-patch.json` file, and such a file added
//! to a reconstruction as a new point (see
//! ``specs/core/reconstruction/patch-file.md``).

use std::path::PathBuf;
use std::sync::Mutex;

use pyo3::exceptions::{PyIndexError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::progress::{Event, Level, Progress};
use sfmtool_core::reconstruction::patch_file::{LoadPatchReport, PatchFileError};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::format_errors::{read_err, write_err};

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

#[pymethods]
impl PySfmrReconstruction {
    /// Write point ``point_index``'s patch to ``path`` as a
    /// ``.sfmr-patch.json`` file (see
    /// ``specs/formats/sfmr-patch-file-format.md``): the point, its patch
    /// frame, its patch surface and stored bitmap where this reconstruction
    /// holds them, and for each observation its image name, keypoint, camera
    /// centre, visibility bits and the photograph pixel each texel lands on,
    /// through the surface where it is measured.
    ///
    /// Raises ``IndexError`` for a point index past the points,
    /// ``ValueError`` for a point with no patch, an observation of an image
    /// with no pose, a reconstruction without inline keypoints, or a point
    /// the format cannot hold (fewer than two observations), and ``OSError``
    /// where the file cannot be written.
    fn save_patch(&self, py: Python<'_>, point_index: usize, path: PathBuf) -> PyResult<()> {
        let inner = self.inner();
        py.detach(|| inner.save_patch(point_index, &path))
            .map_err(|e| patch_file_err(e, true))
    }

    /// This reconstruction with the patch of the ``.sfmr-patch.json`` file at
    /// ``path`` added as a new point, after every point it holds, and a report
    /// of how well the file matched it.
    ///
    /// Observations are matched to this reconstruction's images by name; one
    /// whose image it does not hold is left off and named in the report. The
    /// load never refuses because world coordinates differ: it measures, per
    /// image, the distance between the file's camera centre and this one's,
    /// and how far the file's patch centre projects through this one's
    /// cameras from the file's keypoints, and warns (``UserWarning``, and the
    /// report's ``warnings``) where they pass the report's tolerances. Where
    /// this reconstruction holds patch surfaces at the file's resolution the
    /// point keeps the file's height field, status and visibility bits; where
    /// it holds them at another, or the file has none, the point is
    /// unmeasured; where it holds none, the point gets none. Every other
    /// point is kept as it is.
    ///
    /// Returns:
    ///     ``(SfmrReconstruction, report)``. The report carries
    ///     ``point_index`` (the new point's), per loaded observation
    ///     ``image_names``, ``image_indexes``, ``camera_center_distances`` and
    ///     ``reprojection_errors_px`` (``None`` where not measured),
    ///     ``missing_image_names``, ``max_camera_center_distance``,
    ///     ``camera_center_tolerance`` (``None`` for a point at infinity),
    ///     ``median_reprojection_error_px``, ``max_reprojection_error_px``,
    ///     ``median_reprojection_tolerance_px``,
    ///     ``max_reprojection_tolerance_px``, ``patch_surface``
    ///     (``"kept"``, ``"unmeasured"`` or ``"not_held"``),
    ///     ``patch_bitmap`` (``"kept"``, ``"blank"`` or ``"not_held"``),
    ///     ``patch_frame_kept`` and ``warnings``.
    ///
    /// Raises ``OSError`` where the file cannot be read or breaks a rule of
    /// the format, and ``ValueError`` where this reconstruction identifies its
    /// observations by ``.sift`` features or holds fewer of the file's images
    /// than a point needs.
    fn load_patch(&self, py: Python<'_>, path: PathBuf) -> PyResult<(Self, Py<PyAny>)> {
        let warnings = Mutex::new(Vec::<String>::new());
        let sink = |event: Event<'_>| {
            if let Event::Message {
                level: Level::Warn,
                text,
                ..
            } = event
            {
                warnings
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(text.to_owned());
            }
        };
        let inner = self.inner();
        let (value, report) = py
            .detach(|| inner.load_patch(&path, &Progress::to(&sink)))
            .map_err(|e| patch_file_err(e, false))?;
        let category = py.get_type::<PyUserWarning>();
        for text in warnings.into_inner().unwrap_or_else(|e| e.into_inner()) {
            let message =
                std::ffi::CString::new(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
            PyErr::warn(py, &category, &message, 1)?;
        }
        Ok((
            Self::new(value),
            report_to_py(py, &report)?.into_any().unbind(),
        ))
    }
}
