// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.render_patch_surfaces`: the nearest measured patch
//! surface each pixel of a canvas over one photograph shows, which
//! `sfm render-patches` composites onto the photograph (see
//! ``specs/core/patch/patch-cloud.md`` § "Rendering measured surfaces into a
//! photograph").

use numpy::ndarray::{Array1, Array2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::patch::surface_render::{
    render_patch_surfaces as core_render, PatchSurfaceRenderError, PatchSurfaceRenderOptions,
};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::read_only;
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for `e`.
fn to_py_err(e: PatchSurfaceRenderError) -> PyErr {
    let message = e.to_string();
    match e {
        PatchSurfaceRenderError::ImageIndex { .. } => PyIndexError::new_err(message),
        PatchSurfaceRenderError::Cancelled => PyInterruptedError::new_err(message),
        PatchSurfaceRenderError::Options(_)
        | PatchSurfaceRenderError::NoBitmaps
        | PatchSurfaceRenderError::Frames(_) => PyValueError::new_err(message),
    }
}

/// An `(n, 3)` array of `rows`.
fn rows3(rows: &[[f32; 3]]) -> Array2<f32> {
    Array2::from_shape_fn((rows.len(), 3), |(i, c)| rows[i][c])
}

#[pymethods]
impl PySfmrReconstruction {
    /// The nearest measured patch surface each pixel of a canvas over image
    /// ``image_index`` shows, found by marching each pixel's ray through each
    /// measured patch's height field, as SfM Explorer's Patches point style
    /// draws it.
    ///
    /// The surfaces drawn are those of the finite points whose patch surface
    /// is measured and whose height field is not flat, where the bitmaps, if
    /// any, are at the surface's resolution; every other patch is left to be
    /// drawn as its flat square. Canvas pixel ``(x, y)`` is the ray through
    /// the photograph's point ``((x + 0.5) / pixel_scale, (y + 0.5) /
    /// pixel_scale)``. See ``specs/core/patch/patch-cloud.md`` § "Rendering
    /// measured surfaces into a photograph".
    ///
    /// Args:
    ///     image_index: The image.
    ///     width: The canvas's width in pixels.
    ///     height: The canvas's height in pixels.
    ///     pixel_scale: Canvas pixels per photograph pixel.
    ///     patch_scale: The factor on each patch's half-extent vectors about
    ///         its point; the surface scales with its square.
    ///     color: Read each hit's colour from the stored bitmap; a texel
    ///         whose alpha is 0 is then a hole the ray passes through.
    ///     both_sides: Count a hit from below the surface as well as from
    ///         above.
    ///     progress: A ``sfmtool.progress.Progress`` the render reports
    ///         through: the count of ``patches`` marched. Cancelling it stops
    ///         the render. The GIL is released while the render runs.
    ///
    /// Returns:
    ///     A dict of read-only arrays: ``surface_points`` (int64, the points
    ///     drawn as their surface, ascending), and one entry per covered
    ///     pixel, in ascending order of ``pixels``: ``pixels`` (int64,
    ///     ``y * width + x``), ``distances`` (float32, from the camera centre
    ///     to the hit), ``points`` (int64), ``normals`` (``(M, 3)`` float32,
    ///     the surface's unit world normal at the hit), and with ``color``
    ///     ``colors`` (``(M, 3)`` float32 RGB in 0 to 255) and ``alphas``
    ///     (float32, 0 to 1), which are ``None`` without it.
    ///
    /// Raises:
    ///     IndexError: ``image_index`` is past the images.
    ///     ValueError: an empty canvas, a scale that is not finite and above
    ///         0, ``color`` with no stored bitmaps, or inconsistent patch
    ///         frame columns.
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: ``progress`` was cancelled.
    // A Python docstring, not Rust prose (see drop_image_adjustments.rs).
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        image_index,
        *,
        width,
        height,
        pixel_scale=1.0,
        patch_scale=1.0,
        color=false,
        both_sides=false,
        progress=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_patch_surfaces<'py>(
        &self,
        py: Python<'py>,
        image_index: usize,
        width: usize,
        height: usize,
        pixel_scale: f64,
        patch_scale: f64,
        color: bool,
        both_sides: bool,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = PatchSurfaceRenderOptions {
            width,
            height,
            pixel_scale,
            patch_scale,
            color,
            both_sides,
        };
        let recon = self.inner();
        // The surfaces are rendered on the rayon pool, whose events run no
        // signal handler.
        let render = run(py, progress.as_deref(), Watch::Polled, |progress| {
            core_render(recon, image_index, &options, progress)
        })?
        .map_err(to_py_err)?;
        let ints = |v: &[usize]| Array1::from_iter(v.iter().map(|&x| x as i64));
        let out = PyDict::new(py);
        out.set_item(
            "surface_points",
            read_only(ints(&render.surface_points).into_pyarray(py)),
        )?;
        out.set_item("pixels", read_only(ints(&render.pixels).into_pyarray(py)))?;
        out.set_item(
            "distances",
            read_only(Array1::from(render.distances).into_pyarray(py)),
        )?;
        out.set_item("points", read_only(ints(&render.points).into_pyarray(py)))?;
        out.set_item(
            "normals",
            read_only(rows3(&render.normals).into_pyarray(py)),
        )?;
        if color {
            out.set_item("colors", read_only(rows3(&render.colors).into_pyarray(py)))?;
            out.set_item(
                "alphas",
                read_only(Array1::from(render.alphas).into_pyarray(py)),
            )?;
        } else {
            out.set_item("colors", py.None())?;
            out.set_item("alphas", py.None())?;
        }
        Ok(out)
    }
}
