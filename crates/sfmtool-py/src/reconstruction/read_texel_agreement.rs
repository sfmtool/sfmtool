// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.read_texel_agreement`: per texel of each measured
//! patch surface, how well the views that see it agree, each view's own part
//! of that, and how many views saw it (see
//! ``specs/core/patch/texel-agreement-reading.md``).

use numpy::ndarray::{Array1, Array3};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyInterruptedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::texel_agreement::{
    read_reconstruction_texel_agreement, TexelAgreement, TexelAgreementError,
    TexelAgreementOptions, TexelOffsetSearch,
};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::read_only;
use crate::patches::args::parse_sampler;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for `e`.
fn to_py_err(e: TexelAgreementError) -> PyErr {
    let message = e.to_string();
    match e {
        TexelAgreementError::PointOutOfRange { .. } => PyIndexError::new_err(message),
        TexelAgreementError::Cancelled => PyInterruptedError::new_err(message),
        TexelAgreementError::Photograph(_) => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// The `(n, R, R)` stack of one per-texel column of each reading.
fn stack<T: Copy + numpy::Element>(
    readings: &[(usize, TexelAgreement)],
    r: usize,
    column: impl Fn(&TexelAgreement) -> Option<&[T]>,
    fill: T,
) -> Array3<T> {
    let mut out = Array3::from_elem((readings.len(), r, r), fill);
    for (i, (_, reading)) in readings.iter().enumerate() {
        for (k, &value) in column(reading).unwrap_or(&[]).iter().enumerate() {
            out[[i, k / r, k % r]] = value;
        }
    }
    out
}

#[pymethods]
impl PySfmrReconstruction {
    /// Read how well the photographs agree at each texel of each measured
    /// patch surface, at its stored heights: the views' pooled residual over
    /// a small window, its degrees of freedom, each view's own part of it,
    /// and how many views saw the texel. See
    /// ``specs/core/patch/texel-agreement-reading.md``.
    ///
    /// Each point is read through its stored patch frame from each
    /// observation, anchored on the observation's keypoint and through its
    /// visibility bits; an excluded texel is not read. To read a surface
    /// other than the stored one (filled heights at excluded texels, other
    /// bits), store it with ``clone_with_changes`` first.
    ///
    /// With ``search_half_extents`` the reading also searches the residual at
    /// offsets from the stored heights, as a diagnostic. Its best offsets
    /// are not heights to use: on the checked-in ground truths they make
    /// overlapping patches agree worse, and a view held out of the search
    /// agree no better, than the stored heights.
    ///
    /// Args:
    ///     images: One source image (HxWxC uint8 numpy array) per
    ///         reconstruction image, or an :class:`ImagePyramidSet`.
    ///     points: The points to read; ``None`` (the default) reads every
    ///         point whose patch surface is measured.
    ///     window_radius: The window's radius in texels; the window is
    ///         ``(2r + 1)²`` texels.
    ///     sampler: ``"per_view"`` (the default), ``"bilinear"``,
    ///         ``"bilinear_mip"`` or ``"anisotropic"``.
    ///     search_half_extents: ``None`` (the default) for no search, or how
    ///         far the diagnostic search reaches either side, in
    ///         half-extents.
    ///     step_half_extents: The search's step, in half-extents.
    ///     progress: A ``sfmtool.progress.Progress`` the reading reports
    ///         through: the count of ``patches`` read. Cancelling it stops
    ///         the reading. The GIL is released while the reading runs.
    ///
    /// Returns:
    ///     A dict of read-only arrays: ``points`` (int64, the points read,
    ///     ascending); per point read, ``(n, R, R)`` float32 ``residuals``,
    ///     uint32 ``degrees_of_freedom`` and uint32 ``view_counts``, the
    ///     float NaN and the counts 0 at a texel not read; ``view_residuals``,
    ///     a list with one ``(K, R, R)`` float32 array per point read, one row
    ///     per observation of its track; ``search_offsets`` and
    ///     ``search_residuals``, ``(n, R, R)`` float32, or ``None`` with no
    ///     search; and int64 ``unmeasured`` and ``at_infinity``, the points
    ///     asked for that were not read because their surface is not
    ///     measured or they are points at infinity.
    ///
    /// Raises:
    ///     IndexError: a point is past the points.
    ///     ValueError: an option out of its range, a reconstruction with no
    ///         patch surface or no inline keypoints, or images that do not
    ///         match the cameras.
    ///     RuntimeError: a photograph could not be read.
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: ``progress`` was cancelled.
    // A Python docstring, not Rust prose (see drop_image_adjustments.rs).
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        images,
        *,
        points=None,
        window_radius=1,
        sampler="per_view",
        search_half_extents=None,
        step_half_extents=0.05,
        progress=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_texel_agreement<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        points: Option<Vec<usize>>,
        window_radius: usize,
        sampler: &str,
        search_half_extents: Option<f64>,
        step_half_extents: f64,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = TexelAgreementOptions {
            window_radius,
            sampler: parse_sampler(sampler)?,
            offset_search: search_half_extents.map(|search| TexelOffsetSearch {
                search_half_extents: search,
                step_half_extents,
            }),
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
        // The points are read on the rayon pool, whose events run no signal
        // handler.
        let read = run(py, progress.as_deref(), Watch::Polled, |progress| {
            read_reconstruction_texel_agreement(
                recon,
                &views,
                points.as_deref(),
                &RegionPool::for_kernel_call(),
                &options,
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
        out.set_item(
            "residuals",
            read_only(stack(readings, r, |x| Some(&x.residuals), f32::NAN).into_pyarray(py)),
        )?;
        out.set_item(
            "degrees_of_freedom",
            read_only(stack(readings, r, |x| Some(&x.degrees_of_freedom), 0u32).into_pyarray(py)),
        )?;
        out.set_item(
            "view_counts",
            read_only(stack(readings, r, |x| Some(&x.view_counts), 0u32).into_pyarray(py)),
        )?;
        let per_view = PyList::empty(py);
        for (_, reading) in readings {
            let k = reading.view_residuals.len() / (r * r).max(1);
            let rows = Array3::from_shape_vec((k, r, r), reading.view_residuals.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            per_view.append(read_only(rows.into_pyarray(py)))?;
        }
        out.set_item("view_residuals", per_view)?;
        if options.offset_search.is_some() {
            out.set_item(
                "search_offsets",
                read_only(
                    stack(
                        readings,
                        r,
                        |x| x.offset_search.as_ref().map(|s| &s.offsets[..]),
                        f32::NAN,
                    )
                    .into_pyarray(py),
                ),
            )?;
            out.set_item(
                "search_residuals",
                read_only(
                    stack(
                        readings,
                        r,
                        |x| x.offset_search.as_ref().map(|s| &s.residuals[..]),
                        f32::NAN,
                    )
                    .into_pyarray(py),
                ),
            )?;
        } else {
            out.set_item("search_offsets", py.None())?;
            out.set_item("search_residuals", py.None())?;
        }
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
