// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.select_point_subset`: choosing a subset of a
//! reconstruction's points and observations under a point cap, a per-image cap
//! and a per-image floor, in an order the caller names, and
//! `SfmrReconstruction.filter_observations_by_mask`: the reconstruction those
//! masks describe (see ``specs/core/reconstruction/point-subset.md``).

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::{PyInterruptedError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::reconstruction::point_subset::{
    PointOrder, PointSubsetError, PointSubsetOptions,
};
use sfmtool_core::reconstruction::ReconstructionError;

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for a selection's error.
fn subset_err(e: PointSubsetError) -> PyErr {
    let message = e.to_string();
    match e {
        PointSubsetError::Cancelled => PyInterruptedError::new_err(message),
        PointSubsetError::Reconstruction(
            ReconstructionError::SiftRead { .. } | ReconstructionError::Photograph(_),
        ) => PyOSError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// A contiguous boolean array's flags.
fn flags(array: &PyReadonlyArray1<'_, bool>, name: &str) -> PyResult<Vec<bool>> {
    array
        .as_slice()
        .map(<[bool]>::to_vec)
        .map_err(|e| PyValueError::new_err(format!("{name} must be a contiguous array: {e}")))
}

#[pymethods]
impl PySfmrReconstruction {
    /// Choose a subset of this reconstruction's points and observations.
    ///
    /// The selection works in the images ``images`` marks (every image by
    /// default). A point is eligible when it has at least
    /// ``min_track_length`` observations there. The eligible points are taken
    /// in ``order``: a point is kept when at least ``min_track_length`` of its
    /// observations are in selected images still under
    /// ``max_observations_per_image``, with those observations, until
    /// ``max_points`` points are kept. Then each selected image left with
    /// fewer than ``min_observations_per_image`` observations takes further
    /// points it observes, in the same order, until it has that many or runs
    /// out, even past ``max_points``. Points at infinity are eligible and kept
    /// like finite ones and counted apart. The result depends only on the
    /// reconstruction and the arguments. See
    /// ``specs/core/reconstruction/point-subset.md``.
    ///
    /// Args:
    ///     max_points: The most points the first pass keeps, or ``None``.
    ///     max_observations_per_image: The most observations kept in one
    ///         image, or ``None``.
    ///     min_observations_per_image: The floor each selected image is
    ///         topped up to where it has the observations. The top-up takes
    ///         the points an image observes, so it favours long tracks, and
    ///         where it takes a large share of the kept points the subset's
    ///         track lengths and errors move away from the whole's; pass ``0``
    ///         where that distribution matters.
    ///     min_track_length: The fewest observations a kept point keeps.
    ///     order: ``"random"`` (a seeded random order, whose main pass keeps
    ///         the distribution of every per-point quantity in expectation),
    ///         ``"spread"`` (coarse to fine over the space the points occupy,
    ///         seeded) or ``"rank"`` (``rank`` ascending, ties by index).
    ///     seed: The seed of ``"random"`` and ``"spread"``.
    ///     rank: One float per point for ``order="rank"``, lower first.
    ///     images: One bool per image, the images to select in, or ``None``.
    ///     progress: A ``sfmtool.progress.Progress`` that receives the
    ///         selection's phases and the count of points walked. Cancelling
    ///         it stops the selection. The GIL is released while it runs.
    ///
    /// Returns:
    ///     A dict: ``keep_point`` (``(N,)`` bool), ``keep_observation`` (one
    ///     bool per row of the track arrays), the counts
    ///     ``points_eligible``, ``infinity_points_eligible``,
    ///     ``points_kept``, ``infinity_points_kept``,
    ///     ``points_kept_for_coverage`` and ``observations_kept``, and
    ///     ``images_below_minimum`` (``uint32`` image indexes). Pass the two
    ///     masks to :meth:`filter_observations_by_mask` for the
    ///     reconstruction they describe.
    ///
    /// Raises:
    ///     ValueError: for an unknown order, a ``rank`` given or missing
    ///         against ``order``, and the errors the selection names (a zero
    ///         cap, a floor above the cap, a NaN rank, a wrong length).
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: when ``progress`` was cancelled.
    // This is a Python docstring (rendered by `help()`), not Rust prose: its
    // indented `Args:` / `Returns:` continuation paragraphs read as Markdown
    // indented code blocks, which rustdoc then tries to parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        max_points = None,
        *,
        max_observations_per_image = None,
        min_observations_per_image = sfmtool_core::reconstruction::point_subset::DEFAULT_MIN_OBSERVATIONS_PER_IMAGE,
        min_track_length = 2,
        order = "random",
        seed = 0,
        rank = None,
        images = None,
        progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn select_point_subset<'py>(
        &self,
        py: Python<'py>,
        max_points: Option<usize>,
        max_observations_per_image: Option<usize>,
        min_observations_per_image: usize,
        min_track_length: usize,
        order: &str,
        seed: u64,
        rank: Option<PyReadonlyArray1<'py, f64>>,
        images: Option<PyReadonlyArray1<'py, bool>>,
        progress: Option<PyRef<'py, PyProgress>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let order = match (order, rank) {
            ("random", None) => PointOrder::Random { seed },
            ("spread", None) => PointOrder::Spread { seed },
            ("rank", Some(rank)) => PointOrder::Rank(
                rank.as_slice()
                    .map_err(|e| {
                        PyValueError::new_err(format!("rank must be a contiguous array: {e}"))
                    })?
                    .to_vec(),
            ),
            ("rank", None) => {
                return Err(PyValueError::new_err(
                    "order=\"rank\" needs a rank: one float per point",
                ))
            }
            ("random" | "spread", Some(_)) => {
                return Err(PyValueError::new_err(format!(
                    "a rank is read only with order=\"rank\", and the order is {order:?}"
                )))
            }
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "unknown order {other:?} (expected \"random\", \"spread\" or \"rank\")"
                )))
            }
        };
        let options = PointSubsetOptions {
            max_points,
            max_observations_per_image,
            min_observations_per_image,
            min_track_length,
            images: images.map(|i| flags(&i, "images")).transpose()?,
        };
        let recon = self.inner();
        let subset = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.select_point_subset(&order, &options, p)
        })?
        .map_err(subset_err)?;
        let report = subset.report;
        let dict = PyDict::new(py);
        dict.set_item("keep_point", subset.keep_point.into_pyarray(py))?;
        dict.set_item("keep_observation", subset.keep_observation.into_pyarray(py))?;
        dict.set_item("points_eligible", report.points_eligible)?;
        dict.set_item("infinity_points_eligible", report.infinity_points_eligible)?;
        dict.set_item("points_kept", report.points_kept)?;
        dict.set_item("infinity_points_kept", report.infinity_points_kept)?;
        dict.set_item("points_kept_for_coverage", report.points_kept_for_coverage)?;
        dict.set_item("observations_kept", report.observations_kept)?;
        dict.set_item(
            "images_below_minimum",
            report.images_below_minimum.into_pyarray(py),
        )?;
        Ok(dict)
    }

    /// This reconstruction with only the points ``keep_point`` marks and the
    /// observations ``keep_observation`` marks, as a new reconstruction.
    ///
    /// ``keep_point`` has one entry per point and ``keep_observation`` one
    /// per row of the track arrays, as :meth:`select_point_subset` returns
    /// them. An observation of a dropped point goes with it; the kept points
    /// are renumbered in order, and every per-point and per-observation column
    /// travels with its point or observation. A point that lost an
    /// observation has its RMS reprojection error scored again over the
    /// observations it keeps (from the inline keypoints, or else from the
    /// ``.sift`` files of its images), and the depth statistics are computed
    /// again. ``progress``, a ``sfmtool.progress.Progress``, receives its
    /// two phases: taking out the rows, and scoring the points again.
    /// Cancelling it stops the call. The GIL is released while it runs.
    ///
    /// Raises:
    ///     ValueError: A mask has the wrong length or is not contiguous, or
    ///         keeps a point with none of its observations.
    ///     OSError: A ``.sift`` file could not be read.
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: when ``progress`` was cancelled.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (keep_point, keep_observation, *, progress = None))]
    fn filter_observations_by_mask(
        &self,
        py: Python<'_>,
        keep_point: PyReadonlyArray1<'_, bool>,
        keep_observation: PyReadonlyArray1<'_, bool>,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<PySfmrReconstruction> {
        let keep_point = flags(&keep_point, "keep_point")?;
        let keep_observation = flags(&keep_observation, "keep_observation")?;
        let recon = self.inner();
        let out = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.filter_observations_by_mask(&keep_point, &keep_observation, p)
        })?
        .map_err(subset_err)?;
        Ok(PySfmrReconstruction::new(out))
    }
}
