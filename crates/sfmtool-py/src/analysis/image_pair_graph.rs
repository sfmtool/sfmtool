// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for image pair graph operations.

use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

use sfmtool_core::analysis::image_pair_graph::{
    reconstruction_camera_directions, reconstruction_covisibility_pairs,
    reconstruction_frustum_intersection_pairs, FrustumIntersectionOptions,
};

use crate::helpers::value_err;
use crate::PySfmrReconstruction;

/// The world-space viewing direction of each of a reconstruction's images.
///
/// A camera looks down its own −Z axis, so an image's direction is
/// ``R_world_from_cam @ (0, 0, -1)``: an image with the identity rotation
/// looks along world −Z.
///
/// Args:
///     recon: the ``SfmrReconstruction``.
///
/// Returns:
///     An ``(N, 3)`` float64 array of unit vectors, one row per image.
#[pyfunction]
#[pyo3(name = "compute_camera_directions")]
pub fn compute_camera_directions_py<'py>(
    py: Python<'py>,
    recon: PyRef<'py, PySfmrReconstruction>,
) -> Bound<'py, PyArray2<f64>> {
    let n = recon.inner().image_count();
    let flat = reconstruction_camera_directions(recon.inner());
    ndarray::Array2::from_shape_vec((n, 3), flat)
        .expect("three values per image")
        .into_pyarray(py)
}

/// The pairs of a reconstruction's images that share points.
///
/// Pairs whose viewing directions differ by more than
/// ``angle_threshold_deg`` are left out.
///
/// Args:
///     recon: the ``SfmrReconstruction``.
///     angle_threshold_deg: the largest angle between the two images'
///         viewing directions, in degrees.
///
/// Returns:
///     A list of ``(i, j, count)`` tuples, ``i < j`` image indexes and the
///     number of points both observe, sorted by count descending.
#[pyfunction]
#[pyo3(name = "build_covisibility_pairs")]
#[pyo3(signature = (recon, angle_threshold_deg=90.0))]
pub fn build_covisibility_pairs_py(
    py: Python<'_>,
    recon: PyRef<'_, PySfmrReconstruction>,
    angle_threshold_deg: f64,
) -> PyResult<Vec<(u32, u32, u32)>> {
    let inner = recon.inner();
    py.detach(|| reconstruction_covisibility_pairs(inner, angle_threshold_deg))
        .map_err(value_err)
}

/// The pairs of a reconstruction's images whose view frustums overlap, by
/// Monte Carlo volume estimation.
///
/// Each image's frustum runs from the ``near_percentile`` to the
/// ``far_percentile`` depth of its stored depth histogram, through the
/// pinhole part of its intrinsics; an image with no histogram range is left
/// out. Pairs whose viewing directions differ by more than
/// ``angle_threshold_deg`` are left out. The result is the same for the same
/// ``seed``.
///
/// Args:
///     recon: the ``SfmrReconstruction``.
///     near_percentile: depth percentile of each near plane.
///     far_percentile: depth percentile of each far plane.
///     num_samples: Monte Carlo samples per pair and direction.
///     angle_threshold_deg: the largest angle between the two images'
///         viewing directions, in degrees.
///     seed: seed of the random samples.
///
/// Returns:
///     A list of ``(i, j, volume)`` tuples, ``i < j`` image indexes and the
///     estimated volume both frustums hold, sorted by volume descending.
///
/// Raises:
///     ValueError: no image of ``recon`` has depth statistics, or one is an
///         ``EQUIRECTANGULAR`` panorama, which has no view frustum.
#[pyfunction]
#[pyo3(name = "build_frustum_intersection_pairs")]
#[pyo3(signature = (
    recon, near_percentile=5.0, far_percentile=95.0,
    num_samples=100, angle_threshold_deg=90.0, seed=42
))]
pub fn build_frustum_intersection_pairs_py(
    py: Python<'_>,
    recon: PyRef<'_, PySfmrReconstruction>,
    near_percentile: f64,
    far_percentile: f64,
    num_samples: usize,
    angle_threshold_deg: f64,
    seed: u64,
) -> PyResult<Vec<(u32, u32, f64)>> {
    let options = FrustumIntersectionOptions {
        near_percentile,
        far_percentile,
        num_samples,
        angle_threshold_deg,
        seed,
    };
    let inner = recon.inner();
    py.detach(|| reconstruction_frustum_intersection_pairs(inner, &options))
        .map_err(value_err)
}

// ── Registration ──────────────────────────────────────────────────────────

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_camera_directions_py, m)?)?;
    m.add_function(wrap_pyfunction!(build_covisibility_pairs_py, m)?)?;
    m.add_function(wrap_pyfunction!(build_frustum_intersection_pairs_py, m)?)?;
    Ok(())
}
