// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the far-field rotation initialization
//! (``sfmtool._sfmtool.geometry.rotation_init``; see
//! ``specs/core/geometry/rotation-init.md``).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::{
    rotation_init as core_rotation_init, RotationInitError, RotationInitOptions,
    RotationInitOutcome,
};

use crate::geometry::reconstruction_growth::{read_rows, rows_to_py};
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for a refused call: `InterruptedError` for a
/// cancellation, `ValueError` for refused input.
fn rotation_init_err(e: RotationInitError) -> PyErr {
    let message = e.to_string();
    match e {
        RotationInitError::Cancelled => PyInterruptedError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// Build an initial multi-camera reconstruction from cluster tracks by
/// far-field rotation initialization (see ``specs/core/geometry/rotation-init.md``).
///
/// Parallax-free (far-field) correspondences fix rotations between image
/// pairs through conjugate homographies ``H = K R K^-1`` (spanning-tree
/// propagation plus chordal-mean rotation averaging over the largest
/// connected component); parallax-bearing (near-field) correspondences then
/// supply the metric side — a linear seed baseline, triangulated structure,
/// and rotation-locked translation growth — finishing with one staged bundle
/// adjustment at fixed ``f0`` (the far-field clusters modeled at infinity).
/// Poses are world-to-camera in the canonical frame (the camera looks along
/// −Z); the seed pair's baseline defines unit scale.
///
/// Args:
///     cluster_indexes: (n_obs,) uint32 cluster id per observation,
///         nondecreasing (each distinct cluster is a contiguous run), each
///         below 2**27.
///     image_indexes: (n_obs,) uint32 image id per observation, each below
///         2**27.
///     positions_xy: (n_obs, 2) float64 full-pixel keypoint positions of a
///         distortion-free pinhole camera; distorted input gives wrong poses
///         with no error.
///     width: Shared image width; the principal point is the image centre.
///     height: Shared image height.
///     f0: Shared focal in pixels (typically a focal-vote consensus).
///     seed: SplitMix64 seed for the homography RANSAC; same inputs + seed
///         => bit-identical output (default 0).
///     min_images: Pose nothing when the largest rotation component has
///         fewer images than this, or 2 (default 8).
///     max_images: Core size budget for the translation growth, at least 2
///         (default 14).
///     progress: A ``sfmtool.progress.Progress`` that receives the phases
///         ``Rotation edges`` (a count of candidate pairs, unit ``pair``),
///         ``Rotation averaging`` (a count of sweeps, unit ``sweep``),
///         ``Seed baseline``, ``Translation growth`` (a count of posed
///         images, unit ``image``) and ``Finishing adjustment``. Cancelling
///         it stops the call before the next pair, sweep or resection, or
///         inside the adjustment. The GIL is released while it runs.
///
/// Returns:
///     A dict whose ``"outcome"`` says what the call did. ``"posed"``: the
///     dict also holds ``"image_indexes"`` (n_posed,) uint32,
///     ``"quaternions_wxyz"`` (n_posed, 4), ``"translations"`` (n_posed, 3),
///     ``"points"`` (n_clusters, 3) with NaN where absent,
///     ``"point_at_infinity"`` (n_clusters,) bool and ``"inlier_fractions"``
///     (n_posed,). A row of ``points`` that ``point_at_infinity`` marks is a
///     unit world-frame direction; other finite rows are positions. The
///     far-field clusters enter the finishing adjustment as directions, and
///     its storage decision stores every point by what its rays support. The
///     finishing adjustment is the adjustment in passes: a point it set
///     aside is NaN, and ``inlier_fractions`` is each image's share of
///     observations it kept with a residual within five times the noise
///     level it measures.
///     Otherwise the data gave no core, the outcome names why
///     (``"no_rotation_edge"``, ``"component_too_small"``,
///     ``"seed_too_few_near_rows"``, ``"seed_no_direction"`` or
///     ``"seed_too_few_in_front"``) and ``"reason"`` says it in a sentence.
///
/// Raises:
///     ValueError: When ``positions_xy`` is not (n, 2), the arrays are empty
///         or differ in length, ``cluster_indexes`` decreases, a position is
///         not finite, ``f0`` is not finite and positive, ``max_images`` is
///         below 2, or a cluster or image index is at or above 2**27.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    cluster_indexes, image_indexes, positions_xy, width, height, f0, *, seed=0, min_images=8,
    max_images=14, progress=None
))]
pub fn rotation_init<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    width: u32,
    height: u32,
    f0: f64,
    seed: u64,
    min_images: usize,
    max_images: usize,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let clusters = to_contiguous!(cluster_indexes).into_owned();
    let images = to_contiguous!(image_indexes).into_owned();
    let positions = read_rows::<2>(&positions_xy, "positions_xy")?;
    let options = RotationInitOptions {
        seed,
        min_images,
        max_images,
        ..Default::default()
    };
    let outcome = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_rotation_init(
            &clusters, &images, &positions, width, height, f0, &options, progress,
        )
    })?
    .map_err(rotation_init_err)?;

    let d = PyDict::new(py);
    let out = match outcome {
        RotationInitOutcome::Posed(out) => out,
        RotationInitOutcome::NotPosed(reason) => {
            d.set_item("outcome", reason.name())?;
            d.set_item("reason", reason.to_string())?;
            return Ok(d);
        }
    };
    d.set_item("outcome", "posed")?;
    d.set_item("image_indexes", PyArray1::from_vec(py, out.image_indexes))?;
    d.set_item("quaternions_wxyz", rows_to_py(py, &out.quaternions_wxyz)?)?;
    d.set_item("translations", rows_to_py(py, &out.translations)?)?;
    d.set_item("points", rows_to_py(py, &out.points)?)?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_vec(py, out.point_at_infinity),
    )?;
    d.set_item(
        "inlier_fractions",
        PyArray1::from_vec(py, out.inlier_fractions),
    )?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(rotation_init, m)?)?;
    Ok(())
}
