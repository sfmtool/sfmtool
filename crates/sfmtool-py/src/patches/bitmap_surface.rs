// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `BitmapSurface`: what one observation's render of a measured patch
//! follows, the patch's height field and that observation's visibility bits,
//! looked up in a reconstruction that holds patch surfaces.

use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use sfmtool_core::patch::stored_bitmap::BitmapSurface;
use sfmtool_core::reconstruction::PointSet;

use crate::helpers::read_only;
use crate::PySfmrReconstruction;

/// The largest render side `BitmapSurface.shows_samples` takes, the side
/// `OrientedPatch.render_view_tile` renders up to.
const MAX_SAMPLES_RESOLUTION: usize = 1024;

/// What one observation's render of a measured patch follows: the patch's
/// height field and, per texel, whether that observation sees it.
///
/// Pass it as ``surface=`` to :meth:`OrientedPatch.render_view_tile`, which
/// then renders the observation's tile through the surface, with no image
/// data at an excluded texel or at one the observation does not see, or to
/// :meth:`WarpMap.from_patch`, which then maps each sample to where its place
/// on the surface projects. There is no constructor: the two static methods
/// look the surface up in a reconstruction, and return ``None`` where the
/// render is the flat render, so their result is passed on as it is.
/// See ``specs/core/patch/reference-view.md`` § "The stored bitmap".
#[pyclass(name = "BitmapSurface", module = "sfmtool.patches", frozen)]
pub struct PyBitmapSurface {
    pub(crate) inner: BitmapSurface,
}

/// Refuse a point index past `point_set`'s points.
fn check_point(point_set: &PointSet, point_index: usize) -> PyResult<()> {
    let points = point_set.point_count();
    if point_index >= points {
        return Err(PyIndexError::new_err(format!(
            "point_index {point_index} is past the reconstruction's {points} points"
        )));
    }
    Ok(())
}

#[pymethods]
impl PyBitmapSurface {
    /// The surface observation ``observation`` of point ``point_index`` sees:
    /// the point's height field and that observation's visibility bits, or
    /// ``None`` where the observation's render is the flat render, as an
    /// unmeasured point's is.
    ///
    /// ``None`` where ``recon`` holds no patch surface, the point is
    /// unmeasured, or its field is flat (every texel included at height
    /// ``0``) and the observation sees every texel.
    ///
    /// Args:
    ///     recon: The reconstruction.
    ///     point_index: The point.
    ///     observation: The observation's index within the point's own
    ///         track, as :attr:`SfmrReconstruction.reference_observations`
    ///         counts it.
    ///
    /// Returns:
    ///     The :class:`BitmapSurface`, or ``None``.
    ///
    /// Raises:
    ///     IndexError: ``point_index`` is past the reconstruction's points,
    ///         or ``observation`` past the point's track.
    #[staticmethod]
    #[pyo3(signature = (recon, point_index, observation))]
    fn of_observation(
        recon: &PySfmrReconstruction,
        point_index: usize,
        observation: usize,
    ) -> PyResult<Option<Self>> {
        let point_set = &recon.inner().point_set;
        check_point(point_set, point_index)?;
        let start = point_set.observation_offsets[point_index];
        let track = point_set.observation_offsets[point_index + 1] - start;
        if observation >= track {
            return Err(PyIndexError::new_err(format!(
                "observation {observation} is past point {point_index}'s {track} observations"
            )));
        }
        Ok(
            BitmapSurface::of_observation(point_set, point_index, start + observation)
                .map(|inner| Self { inner }),
        )
    }

    /// The surface a view of point ``point_index`` that is not one of its
    /// observations sees: the point's height field with every included texel
    /// seen, the row an observation an edit adds takes, or ``None`` where
    /// that render is the flat render, as an unmeasured point's is.
    ///
    /// Args:
    ///     recon: The reconstruction.
    ///     point_index: The point.
    ///
    /// Returns:
    ///     The :class:`BitmapSurface`, or ``None``.
    ///
    /// Raises:
    ///     IndexError: ``point_index`` is past the reconstruction's points.
    #[staticmethod]
    #[pyo3(signature = (recon, point_index))]
    fn of_new_observation(
        recon: &PySfmrReconstruction,
        point_index: usize,
    ) -> PyResult<Option<Self>> {
        let point_set = &recon.inner().point_set;
        check_point(point_set, point_index)?;
        Ok(BitmapSurface::of_new_observation(point_set, point_index).map(|inner| Self { inner }))
    }

    /// ``R``, the height field's side in texels.
    #[getter]
    fn resolution(&self) -> usize {
        self.inner.heights.resolution()
    }

    /// The ``(R, R)`` float64 height field, row ``y`` and column ``x``, in
    /// half-extents along the patch frame's normal; ``NaN`` at an excluded
    /// texel. Read-only.
    #[getter]
    fn heights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let r = self.inner.heights.resolution();
        let heights = numpy::ndarray::Array2::from_shape_fn((r, r), |(y, x)| {
            self.inner
                .heights
                .texel_height(y * r + x)
                .unwrap_or(f64::NAN)
        });
        read_only(heights.into_pyarray(py))
    }

    /// The ``(R, R)`` bool visibility bits of the observation, ``True`` where
    /// its photograph shows the patch's surface. Read-only.
    #[getter]
    fn visible<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<bool>> {
        let r = self.inner.heights.resolution();
        let visible =
            numpy::ndarray::Array2::from_shape_fn((r, r), |(y, x)| self.inner.visible[y * r + x]);
        read_only(visible.into_pyarray(py))
    }

    /// Which samples of a ``resolution × resolution`` render through this
    /// surface show the patch's surface as the observation sees it: the
    /// texel under the sample is included and its visibility bit is set.
    /// The texel under a sample is that texel where ``resolution`` is ``R``,
    /// and elsewhere the texel nearest the sample's patch coordinates. These
    /// are the samples :meth:`OrientedPatch.render_view_tile` keeps image data
    /// at, before it drops those off the photograph.
    ///
    /// Args:
    ///     resolution: The render's side, from 1 to 1024.
    ///
    /// Returns:
    ///     A ``(resolution, resolution)`` bool array.
    ///
    /// Raises:
    ///     ValueError: ``resolution`` is outside 1 to 1024.
    #[pyo3(signature = (resolution))]
    fn shows_samples<'py>(
        &self,
        py: Python<'py>,
        resolution: usize,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        if !(1..=MAX_SAMPLES_RESOLUTION).contains(&resolution) {
            return Err(PyValueError::new_err(format!(
                "resolution must be in 1..={MAX_SAMPLES_RESOLUTION}, got {resolution}"
            )));
        }
        let r = resolution;
        let shown = numpy::ndarray::Array2::from_shape_fn((r, r), |(row, col)| {
            self.inner.shows_sample(row * r + col, r)
        });
        Ok(shown.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        let r = self.inner.heights.resolution();
        let included = (0..r * r)
            .filter(|&k| self.inner.heights.texel_height(k).is_some())
            .count();
        let seen = (0..r * r)
            .filter(|&k| self.inner.shows_sample(k, r))
            .count();
        format!("BitmapSurface(resolution={r}, included={included}, seen={seen})")
    }
}
