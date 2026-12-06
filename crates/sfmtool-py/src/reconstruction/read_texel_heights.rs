// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.read_texel_heights`: per texel of each measured patch
//! surface, the height offset at which the views agree best, the residual
//! there and how sharply it peaks (see
//! ``specs/core/patch/texel-height-reading.md``).

use numpy::ndarray::{Array1, Array3};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyInterruptedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::texel_heights::{
    read_reconstruction_texel_heights, TexelHeightError, TexelHeightOptions, TexelHeightReading,
};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::read_only;
use crate::patches::args::parse_sampler;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::ProgressCounter;

/// One `f32` column of a reading.
type FloatColumn = fn(&TexelHeightReading) -> &[f32];

/// The Python exception for `e`.
fn to_py_err(e: TexelHeightError) -> PyErr {
    let message = e.to_string();
    match e {
        TexelHeightError::PointOutOfRange { .. } => PyIndexError::new_err(message),
        TexelHeightError::Cancelled => PyInterruptedError::new_err(message),
        TexelHeightError::Photograph(_) => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// The `(n, R, R)` stack of one column of each reading.
fn stack<T: Copy + numpy::Element>(
    readings: &[(usize, TexelHeightReading)],
    r: usize,
    column: impl Fn(&TexelHeightReading) -> &[T],
    fill: T,
) -> Array3<T> {
    let mut out = Array3::from_elem((readings.len(), r, r), fill);
    for (i, (_, reading)) in readings.iter().enumerate() {
        for (k, &value) in column(reading).iter().enumerate() {
            out[[i, k / r, k % r]] = value;
        }
    }
    out
}

#[pymethods]
impl PySfmrReconstruction {
    /// Read the height of each texel of each measured patch surface from the
    /// photographs: per texel, the offset from its stored height at which
    /// the views that see it agree best, the residual there and at the stored
    /// height, how sharply the residual rises either side, and how many views
    /// saw it. See ``specs/core/patch/texel-height-reading.md``.
    ///
    /// Each point is read through its stored patch frame from each
    /// observation, anchored on the observation's keypoint and through its
    /// visibility bits; an excluded texel is not read. To read a surface
    /// other than the stored one (filled heights at excluded texels, other
    /// bits), store it with ``clone_with_changes`` first.
    ///
    /// Args:
    ///     images: One source image (HxWxC uint8 numpy array) per
    ///         reconstruction image, or an :class:`ImagePyramidSet`.
    ///     points: The points to read; ``None`` (the default) reads every
    ///         point whose patch surface is measured.
    ///     search_half_extents: How far the offsets reach either side of the
    ///         stored height, in half-extents.
    ///     step_half_extents: The offsets' spacing, in half-extents.
    ///     window_radius: The agreement window's radius in texels; the
    ///         window is ``(2r + 1)²`` texels.
    ///     sampler: ``"per_view"`` (the default), ``"bilinear"``,
    ///         ``"bilinear_mip"`` or ``"anisotropic"``.
    ///     progress: A ``ProgressCounter``, set to the count of points read.
    ///         The GIL is released while the reading runs.
    ///
    /// Returns:
    ///     A dict of read-only arrays: ``points`` (int64, the points read,
    ///     ascending); per point read, ``(n, R, R)`` float32 ``offsets``
    ///     (half-extents along the normal, added to the stored height),
    ///     ``residuals`` (at the offset), ``base_residuals`` (at the stored
    ///     height), ``curvatures`` (per half-extent squared, NaN where the
    ///     least residual is at the search's end) and ``sigmas``
    ///     (half-extents), and uint16 ``view_counts``, every float NaN at a
    ///     texel not read; ``view_residuals``, a list with one ``(K, R, R)``
    ///     float32 array per point read, one row per observation of its
    ///     track; and int64 ``unmeasured`` and ``at_infinity``, the points
    ///     asked for that were not read because their surface is not
    ///     measured or they are points at infinity.
    ///
    /// Raises:
    ///     IndexError: a point is past the points.
    ///     ValueError: an option out of its range, a reconstruction with no
    ///         patch surface or no inline keypoints, or images that do not
    ///         match the cameras.
    ///     RuntimeError: a photograph could not be read.
    ///     The exception a signal handler raised while the call ran
    ///     (``KeyboardInterrupt`` for Ctrl+C), which stops it.
    // A Python docstring, not Rust prose (see drop_image_adjustments.rs).
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        images,
        *,
        points=None,
        search_half_extents=1.0,
        step_half_extents=0.05,
        window_radius=1,
        sampler="per_view",
        progress=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_texel_heights<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        points: Option<Vec<usize>>,
        search_half_extents: f64,
        step_half_extents: f64,
        window_radius: usize,
        sampler: &str,
        progress: Option<ProgressCounter>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = TexelHeightOptions {
            search_half_extents,
            step_half_extents,
            window_radius,
            sampler: parse_sampler(sampler)?,
        };
        // Refuse the options before the photographs are decoded.
        options.offsets().map_err(to_py_err)?;
        let recon = self.inner();
        let posed = PosedViews::from_reconstruction(recon);
        let pyramid_set = resolve_pyramids(&posed, images)?;
        let pyramids = pyramid_set.as_slice();
        let views: Vec<Option<ProjectedImage<'_>>> = (0..posed.cameras.len())
            .map(|i| {
                Some(ProjectedImage {
                    camera: &posed.cameras[i],
                    cam_from_world: &posed.poses[i],
                    source: &pyramids[i],
                })
            })
            .collect();
        let read = crate::signals::run_with_progress(py, progress, |progress| {
            read_reconstruction_texel_heights(
                recon,
                &views,
                points.as_deref(),
                &RegionPool::for_kernel_call(),
                &options,
                None,
                progress,
            )
        })?
        .map_err(to_py_err)?;
        let r = recon.point_set.patch_surface().map_or(0, |c| c.resolution);
        let ints = |v: &[usize]| Array1::from_iter(v.iter().map(|&x| x as i64));
        let readings = &read.readings;
        let point_ids: Vec<usize> = readings.iter().map(|(p, _)| *p).collect();
        let out = PyDict::new(py);
        out.set_item("points", read_only(ints(&point_ids).into_pyarray(py)))?;
        let floats: [(&str, FloatColumn); 5] = [
            ("offsets", |x| &x.offsets),
            ("residuals", |x| &x.residuals),
            ("base_residuals", |x| &x.base_residuals),
            ("curvatures", |x| &x.curvatures),
            ("sigmas", |x| &x.sigmas),
        ];
        for (name, column) in floats {
            out.set_item(
                name,
                read_only(stack(readings, r, column, f32::NAN).into_pyarray(py)),
            )?;
        }
        out.set_item(
            "view_counts",
            read_only(stack(readings, r, |x| &x.view_counts, 0u16).into_pyarray(py)),
        )?;
        let per_view = PyList::empty(py);
        for (_, reading) in readings {
            let k = reading.view_residuals.len() / (r * r).max(1);
            let rows = Array3::from_shape_vec((k, r, r), reading.view_residuals.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            per_view.append(read_only(rows.into_pyarray(py)))?;
        }
        out.set_item("view_residuals", per_view)?;
        out.set_item(
            "unmeasured",
            read_only(ints(&read.unmeasured).into_pyarray(py)),
        )?;
        out.set_item(
            "at_infinity",
            read_only(ints(&read.at_infinity).into_pyarray(py)),
        )?;
        Ok(out)
    }
}
