// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the rotation-only start
//! (``sfmtool._sfmtool.geometry.homography_rotation_edges``,
//! ``average_rotations`` and ``fit_rotation_only``; see
//! ``specs/core/geometry/rotation-only-start.md``).

use nalgebra::Matrix3;
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::{
    average_rotations as core_average, fit_rotation_only as core_fit,
    homography_rotation_edges as core_edges, HomographyRotationEdgesOptions, RotationEdge,
    RotationOnlyError,
};

use crate::geometry::reconstruction_growth::{read_rows, rows_to_py};
use crate::geometry::PyCameraIntrinsics;
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for a refused call: `InterruptedError` for a
/// cancellation, `ValueError` for refused input.
fn rotation_only_err(e: RotationOnlyError) -> PyErr {
    let message = e.to_string();
    match e {
        RotationOnlyError::Cancelled => PyInterruptedError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// `(n, 3, 3)` float64 rows as matrices.
fn read_matrices(arr: &PyReadonlyArray3<'_, f64>, name: &str) -> PyResult<Vec<Matrix3<f64>>> {
    let shape = arr.shape();
    if shape[1] != 3 || shape[2] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3, 3), got ({}, {}, {})",
            shape[0], shape[1], shape[2]
        )));
    }
    let flat = to_contiguous!(arr);
    Ok(flat
        .as_chunks::<9>()
        .0
        .iter()
        .map(|c| Matrix3::from_row_slice(c))
        .collect())
}

/// Matrices as an `(n, 3, 3)` float64 array.
fn matrices_to_py<'py>(
    py: Python<'py>,
    matrices: &[Matrix3<f64>],
) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
    let flat: Vec<f64> = matrices
        .iter()
        .flat_map(|m| (0..3).flat_map(move |i| (0..3).map(move |j| m[(i, j)])))
        .collect();
    PyArray1::from_vec(py, flat).reshape([matrices.len(), 3, 3])
}

/// `(n, 2)` uint32 rows.
fn read_pairs(arr: &PyReadonlyArray2<'_, u32>, name: &str) -> PyResult<Vec<[u32; 2]>> {
    if arr.shape()[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 2), got (n, {})",
            arr.shape()[1]
        )));
    }
    let flat = to_contiguous!(arr);
    Ok(flat.as_chunks::<2>().0.to_vec())
}

/// The rotation edges of a capture: per covisible image pair, the rotation a
/// conjugate homography ``H = K R K^-1`` at the shared focal ``f0`` gives,
/// with the pair's shared clusters split into its far field (the
/// homography's inliers) and its near field (see
/// ``specs/core/geometry/rotation-only-start.md``).
///
/// Each image proposes its 3 covisible partners of largest mean feature
/// displacement among those sharing at least 25 clusters with a mean
/// displacement of at least 5% of the image diagonal. A proposed pair is an
/// edge when a homography over its correspondences has at least 12 inliers at
/// 3 px and passes the conjugate-rotation orthogonality test at ``f0``. Every
/// image is read as a distortion-free pinhole at ``f0`` with its principal
/// point at the image centre, so the positions must be pinhole pixels.
///
/// Args:
///     cluster_indexes: (n_obs,) uint32 cluster per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image per observation.
///     positions_xy: (n_obs, 2) float64 full-pixel keypoint positions.
///     width: Shared image width.
///     height: Shared image height.
///     f0: Shared focal in pixels.
///     seed: Seed of the homography RANSAC; same inputs and seed give the
///         same edges bit for bit (default 0).
///     progress: A ``sfmtool.progress.Progress`` that receives the count of
///         candidate pairs tried, in the unit ``pair``. Cancelling it stops
///         the call before the next pair. The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"image_pairs" (n_edges, 2) uint32 with image_a < image_b,
///     "rotations" (n_edges, 3, 3) float64, "offsets" (n_edges + 1,) int64,
///     "cluster_indexes" (n_corr,) uint32, "positions_a" (n_corr, 2),
///     "positions_b" (n_corr, 2), "far_field" (n_corr,) bool}``. Each
///     rotation takes image_a's camera frame to image_b's (``R_b = R R_a``
///     for world-to-camera rotations, canonical frame). Edge ``e``'s
///     correspondences are rows ``offsets[e]:offsets[e + 1]`` of the
///     correspondence arrays, its shared clusters ascending; ``far_field``
///     marks the homography's inliers.
///
/// Raises:
///     ValueError: When the arrays differ in length or have the wrong shape,
///         ``cluster_indexes`` decreases, a position is not finite, ``f0``
///         is not finite and positive, or an image index is at or above
///         2**27.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    cluster_indexes, image_indexes, positions_xy, width, height, f0, *, seed=0, progress=None
))]
pub fn homography_rotation_edges<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    width: u32,
    height: u32,
    f0: f64,
    seed: u64,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let clusters = to_contiguous!(cluster_indexes).into_owned();
    let images = to_contiguous!(image_indexes).into_owned();
    let positions = read_rows::<2>(&positions_xy, "positions_xy")?;
    let options = HomographyRotationEdgesOptions { seed };
    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_edges(
            &clusters, &images, &positions, width, height, f0, &options, progress,
        )
    })?
    .map_err(rotation_only_err)?;

    let pairs: Vec<u32> = out
        .edges
        .iter()
        .flat_map(|e| [e.image_a, e.image_b])
        .collect();
    let rotations: Vec<Matrix3<f64>> = out.edges.iter().map(|e| e.rotation).collect();
    let mut offsets: Vec<i64> = vec![0];
    let (mut cids, mut pa, mut pb, mut far) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in &out.correspondences {
        cids.extend_from_slice(&c.cluster_indexes);
        pa.extend_from_slice(&c.positions_a);
        pb.extend_from_slice(&c.positions_b);
        far.extend_from_slice(&c.far_field);
        offsets.push(cids.len() as i64);
    }
    let d = PyDict::new(py);
    d.set_item(
        "image_pairs",
        PyArray1::from_vec(py, pairs).reshape([out.edges.len(), 2])?,
    )?;
    d.set_item("rotations", matrices_to_py(py, &rotations)?)?;
    d.set_item("offsets", PyArray1::from_vec(py, offsets))?;
    d.set_item("cluster_indexes", PyArray1::from_vec(py, cids))?;
    d.set_item("positions_a", rows_to_py(py, &pa)?)?;
    d.set_item("positions_b", rows_to_py(py, &pb)?)?;
    d.set_item("far_field", PyArray1::from_vec(py, far))?;
    Ok(d)
}

/// World-to-camera rotations from relative rotations between image pairs,
/// over the largest connected component of the graph the pairs form (see
/// ``specs/core/geometry/rotation-only-start.md``).
///
/// The rotations are propagated along a maximum-weight spanning tree grown from
/// the image with the largest summed edge weight, which starts at the
/// identity, then averaged: each image's rotation is re-estimated as the
/// weighted chordal mean of what its edges and its neighbours give, in sweeps
/// over the images in ascending order until no rotation moves more than 0.1
/// degrees, or for 20 sweeps. The largest component is the one with the most
/// images, the one with the lowest image index among ties. Among equal weights
/// the tree takes edges in breadth-first order, so without ``weights`` it is the
/// breadth-first tree from the image with the most edges.
///
/// Args:
///     image_pairs: (n_edges, 2) uint32, the two images of each edge.
///     rotations: (n_edges, 3, 3) float64, each edge's rotation from its
///         first image's camera frame to its second's (``R_b = R R_a``), as
///         ``homography_rotation_edges`` and ``fit_ray_rotation`` give them.
///     weights: Optional (n_edges,) float64, how much each edge is trusted, such
///         as the inlier count of its fit; each finite and positive. The tree
///         prefers the heaviest edges and each edge's term in the chordal mean
///         is scaled by its weight. None gives every edge the weight 1.
///     progress: A ``sfmtool.progress.Progress`` that receives the count of
///         sweeps run, in the unit ``sweep`` with the sweep cap of 20 as its
///         total. Cancelling it stops the call before the next sweep. The GIL
///         is released while it runs.
///
/// Returns:
///     A dict ``{"image_indexes" (n,) uint32 ascending, "rotations" (n, 3, 3)
///     float64 world-to-camera rotations aligned with them, "root" int or
///     None, "sweeps" int}``. Empty arrays and a ``None`` root when there are
///     no edges.
///
/// Raises:
///     ValueError: When an array has the wrong shape, the two arrays differ in
///         length, an edge joins an image to itself, a rotation is not finite or
///         not orthonormal with determinant +1 to within 1e-6, or ``weights``
///         is not one finite positive value per edge.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran.
///     InterruptedError: When ``progress`` was cancelled.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[pyo3(signature = (image_pairs, rotations, *, weights=None, progress=None))]
pub fn average_rotations<'py>(
    py: Python<'py>,
    image_pairs: PyReadonlyArray2<'py, u32>,
    rotations: PyReadonlyArray3<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pairs = read_pairs(&image_pairs, "image_pairs")?;
    let matrices = read_matrices(&rotations, "rotations")?;
    if pairs.len() != matrices.len() {
        return Err(PyValueError::new_err(format!(
            "rotations has {} entries but image_pairs has {}",
            matrices.len(),
            pairs.len()
        )));
    }
    let edges: Vec<RotationEdge> = pairs
        .iter()
        .zip(matrices)
        .map(|(&[a, b], rotation)| RotationEdge {
            image_a: a,
            image_b: b,
            rotation,
        })
        .collect();
    let weights = weights.as_ref().map(|w| to_contiguous!(w).into_owned());
    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_average(&edges, weights.as_deref(), progress)
    })?
    .map_err(rotation_only_err)?;
    let d = PyDict::new(py);
    d.set_item("image_indexes", PyArray1::from_vec(py, out.image_indexes))?;
    d.set_item("rotations", matrices_to_py(py, &out.rotations)?)?;
    d.set_item("root", out.root)?;
    d.set_item("sweeps", out.sweeps)?;
    Ok(d)
}

/// Fit the rotation-only model: every posed image's camera at one shared
/// centre with the given rotation, and every cluster a bearing, a direction
/// at infinity (see ``specs/core/geometry/rotation-only-start.md``).
///
/// A cluster's bearing is the mean viewing direction of its observations in
/// the posed images, the normalised sum of their unit world-frame rays. Each
/// of those observations is reprojected from the bearing through its image's
/// rotation alone and refused when the pixel distance is not below
/// ``max_error_px`` or the bearing has no projection in the image (behind a
/// perspective camera, or outside a lens model's domain). Observations in
/// images that are not posed take no part.
///
/// Args:
///     cameras: List of ``CameraIntrinsics``.
///     camera_indexes: (n_img,) uint32, per image the index of its camera in
///         ``cameras``.
///     posed_images: (n_posed,) uint32, the posed images, each once.
///     rotations: (n_posed, 3, 3) float64 world-to-camera rotations of the
///         posed images, canonical frame, as ``average_rotations`` gives
///         them.
///     cluster_indexes: (n_obs,) uint32 cluster per observation, any order.
///     image_indexes: (n_obs,) uint32 image per observation.
///     positions_xy: (n_obs, 2) float64 pixel positions.
///     max_error_px: The residual at or above which an observation is
///         refused, pixels.
///     progress: A ``sfmtool.progress.Progress`` that receives the count of
///         observations processed over the call's two passes, in the unit
///         ``observation`` with a total of twice the observation count.
///         Cancelling it stops the call at the next chunk of 65536
///         observations. The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"bearings" (n_clusters, 3) float64 unit world-frame
///     directions, NaN for a cluster with no observation in a posed image or
///     whose rays sum to zero; "residuals_px" (n_obs,) float64, NaN for an
///     observation in an image that is not posed and inf where the bearing
///     has no projection; "refused" (n_obs,) bool}``, with ``n_clusters`` the
///     largest cluster index plus one.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, an image
///         index has no ``camera_indexes`` entry, a camera index is not below
///         the camera count, a camera carries a rolling shutter the
///         projection cannot apply, a rotation is not a rotation to within
///         1e-6, a posed image is listed twice, a position is not finite,
///         ``max_error_px`` is not finite and positive, or a cluster index is
///         at or above 2**27.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran.
///     InterruptedError: When ``progress`` was cancelled.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    cameras, camera_indexes, posed_images, rotations, cluster_indexes, image_indexes,
    positions_xy, max_error_px, *, progress=None
))]
pub fn fit_rotation_only<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    camera_indexes: PyReadonlyArray1<'py, u32>,
    posed_images: PyReadonlyArray1<'py, u32>,
    rotations: PyReadonlyArray3<'py, f64>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    max_error_px: f64,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cams: Vec<_> = cameras.iter().map(|c| c.inner.clone()).collect();
    let camera_idx = to_contiguous!(camera_indexes).into_owned();
    let posed = to_contiguous!(posed_images).into_owned();
    let matrices = read_matrices(&rotations, "rotations")?;
    let clusters = to_contiguous!(cluster_indexes).into_owned();
    let images = to_contiguous!(image_indexes).into_owned();
    let positions = read_rows::<2>(&positions_xy, "positions_xy")?;
    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_fit(
            &cams,
            &camera_idx,
            &posed,
            &matrices,
            &clusters,
            &images,
            &positions,
            max_error_px,
            progress,
        )
    })?
    .map_err(rotation_only_err)?;
    let d = PyDict::new(py);
    d.set_item("bearings", rows_to_py(py, &out.bearings)?)?;
    d.set_item("residuals_px", PyArray1::from_vec(py, out.residuals_px))?;
    d.set_item("refused", PyArray1::from_vec(py, out.refused))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(homography_rotation_edges, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(average_rotations, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(fit_rotation_only, m)?)?;
    Ok(())
}
