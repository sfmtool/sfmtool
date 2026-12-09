// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for displacement-neighborhood pose verification and repair
//! (``sfmtool.geometry.verify_poses`` / ``repair_poses``; see
//! ``specs/core/geometry/pose-verification.md``).
//!
//! The substrate travels as its compact serialization — the parallel per-pair
//! arrays ``pair_i`` / ``pair_j`` / ``pair_count`` / ``pair_mean_magnitude``
//! produced by ``ClusterCovisibility.neighborhood_arrays()`` (or persisted by
//! an earlier stage) — so one computation serves a multi-stage pipeline.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use std::borrow::Cow;

use sfmtool_core::features::cluster_match::covisibility::DisplacementNeighborhood;
use sfmtool_core::geometry::pose_verification::{
    repair_poses as core_repair, verify_poses as core_verify, PoseVerification, RepairOptions,
    VerifyOptions,
};
use sfmtool_core::geometry::MAX_RESECTION_IMAGES;

use crate::geometry::reconstruction_growth::{read_observations, read_rows};
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;

/// Everything both kernels share: observations, points, poses, and the
/// reloaded substrate. The kernels check the arrays against each other.
struct VerifyInputs {
    clusters: Vec<u32>,
    images: Vec<u32>,
    positions: Vec<[f64; 2]>,
    points: Vec<[f64; 3]>,
    quats: Vec<[f64; 4]>,
    trans: Vec<[f64; 3]>,
    posed_idx: Vec<u32>,
    neighborhood: DisplacementNeighborhood,
}

#[allow(clippy::too_many_arguments)]
fn read_verify_inputs(
    cluster_indexes: &PyReadonlyArray1<'_, u32>,
    image_indexes: &PyReadonlyArray1<'_, u32>,
    positions_xy: &PyReadonlyArray2<'_, f64>,
    points: &PyReadonlyArray2<'_, f64>,
    quaternions_wxyz: &PyReadonlyArray2<'_, f64>,
    translations: &PyReadonlyArray2<'_, f64>,
    posed_indexes: &PyReadonlyArray1<'_, u32>,
    pair_i: &PyReadonlyArray1<'_, u32>,
    pair_j: &PyReadonlyArray1<'_, u32>,
    pair_count: &PyReadonlyArray1<'_, u32>,
    pair_mean_magnitude: &PyReadonlyArray1<'_, f64>,
) -> PyResult<VerifyInputs> {
    let (clusters, images, positions) =
        read_observations(cluster_indexes, image_indexes, positions_xy)?;
    let points = read_rows::<3>(points, "points")?;
    let quats = read_rows::<4>(quaternions_wxyz, "quaternions_wxyz")?;
    let trans = read_rows::<3>(translations, "translations")?;
    let posed_idx = to_contiguous!(posed_indexes).into_owned();

    let pi: Cow<'_, [u32]> = to_contiguous!(pair_i);
    let pj: Cow<'_, [u32]> = to_contiguous!(pair_j);
    let pc: Cow<'_, [u32]> = to_contiguous!(pair_count);
    let pd: Cow<'_, [f64]> = to_contiguous!(pair_mean_magnitude);
    let n_img = images
        .iter()
        .chain(posed_idx.iter())
        .chain(pi.iter())
        .chain(pj.iter())
        .map(|&i| i as usize + 1)
        .max()
        .unwrap_or(0);
    // The substrate holds a row offset for every image up to the largest
    // index, and the pair arrays are read here alone, so this check is what
    // limits the size of that allocation.
    if n_img > MAX_RESECTION_IMAGES {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "an image index is {}, and an image index must be below {MAX_RESECTION_IMAGES}",
            n_img - 1
        )));
    }
    // The kernels read the magnitude alone, so the substrate reloads without
    // the vector column (its entries stay zero).
    let neighborhood = DisplacementNeighborhood::from_arrays(&pi, &pj, &pc, &pd, None, n_img)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    Ok(VerifyInputs {
        clusters,
        images,
        positions,
        points,
        quats,
        trans,
        posed_idx,
        neighborhood,
    })
}

/// Pack a [`PoseVerification`] into the shared result dict.
fn verification_dict<'py>(py: Python<'py>, out: &PoseVerification) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("resect_flags", PyArray1::from_slice(py, &out.resect_flags))?;
    d.set_item(
        "resect_inlier_fractions",
        PyArray1::from_slice(py, &out.resect_inlier_fractions),
    )?;
    d.set_item(
        "rotation_flags",
        PyArray1::from_slice(py, &out.rotation_flags),
    )?;
    d.set_item(
        "rotation_scores_deg",
        PyArray1::from_slice(py, &out.rotation_scores_deg),
    )?;
    d.set_item("flagged", PyArray1::from_slice(py, &out.flagged))?;
    Ok(d)
}

/// Verify the registered cameras' poses against the displacement
/// neighborhood (see ``specs/core/geometry/pose-verification.md``).
///
/// Screen A flags a camera whose pose cannot be re-derived by re-resecting
/// its own observations. Screen B flags a camera whose median discrepancy
/// between the relative rotation measured from its low-displacement
/// registered neighbours and the pose-implied one reaches the threshold.
/// Identical inputs and seed reproduce identical output bit for bit.
///
/// Args:
///     cluster_indexes: (n_obs,) uint32 cluster id per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image id per observation.
///     positions_xy: (n_obs, 2) float64 full-pixel keypoint positions.
///     camera: Shared ``CameraIntrinsics``.
///     points: (n_clusters, 3) float64 world points (NaN rows are invalid).
///     quaternions_wxyz: (n_posed, 4) float64 registered world-to-camera
///         rotations.
///     translations: (n_posed, 3) float64 registered translations.
///     posed_indexes: (n_posed,) uint32 image ids of the registered poses.
///     pair_i: (n_pairs,) uint32 substrate pair first image.
///     pair_j: (n_pairs,) uint32 substrate pair second image.
///     pair_count: (n_pairs,) uint32 shared-cluster count per pair.
///     pair_mean_magnitude: (n_pairs,) float64 mean keypoint displacement
///         magnitude per pair (pixels). The four pair arrays are the ``"i"``,
///         ``"j"``, ``"count"`` and ``"mean_magnitude"`` columns of the
///         substrate's compact serialization
///         (``ClusterCovisibility.neighborhood_arrays()``); the mean
///         displacement vector is not read here.
///     resect_min_obs: Screen A skips (and flags) a camera with fewer
///         observations of valid points than this (default 8).
///     resect_accept_gate: Screen A clears a camera at or above this
///         all-observation inlier fraction (default 0.30).
///     max_neighbors: Screen B examines at most this many nearest
///         registered neighbours per camera (default 4).
///     min_shared: Substrate shared-cluster floor for a pair to count as a
///         neighbour (default 50).
///     min_pair_correspondences: Screen B skips a pair below this many
///         shared-cluster correspondences (default 30).
///     min_h_inliers: Screen B skips a homography supported by fewer
///         inliers than this (default 20).
///     min_rotation_measurements: Screen B abstains for a camera with fewer
///         usable neighbour measurements than this (default 2).
///     rotation_threshold_deg: Screen B flags at or above this median
///         discrepancy in degrees (default 3.0).
///     seed: Base RANSAC seed (default 0).
///
/// Returns:
///     A dict aligned with ``posed_indexes``: ``{"resect_flags" (n_posed,)
///     bool, "resect_inlier_fractions" (n_posed,), "rotation_flags"
///     (n_posed,) bool, "rotation_scores_deg" (n_posed,) with NaN where
///     screen B abstained, "flagged" (n_posed,) bool}`` (``flagged`` is the
///     union of both screens).
///
/// Raises:
///     ValueError: When the arrays' shapes or lengths do not fit,
///         ``cluster_indexes`` decreases or names a cluster ``points`` has
///         no row for, an image index in the observations, the poses or
///         the pair arrays is 2**23 (8,388,608) or more, ``posed_indexes``
///         names an image twice, a pose is not finite or its quaternion has
///         zero norm, the camera carries a rolling shutter the projection
///         cannot apply, the pair arrays are not a substrate (a pair of an
///         image with itself, a repeated pair), ``resect_accept_gate`` is
///         not between 0 and 1, or ``rotation_threshold_deg`` is NaN. Also
///         when an array with an entry per image cannot be allocated: the
///         call keeps up to 97 bytes for every image index up to the
///         largest it is given, 776 MiB at the bound.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cluster_indexes, image_indexes, positions_xy, camera, points, quaternions_wxyz, translations, posed_indexes, pair_i, pair_j, pair_count, pair_mean_magnitude, *, resect_min_obs=8, resect_accept_gate=0.30, max_neighbors=4, min_shared=50, min_pair_correspondences=30, min_h_inliers=20, min_rotation_measurements=2, rotation_threshold_deg=3.0, seed=0))]
pub fn verify_poses<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    points: PyReadonlyArray2<'py, f64>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    posed_indexes: PyReadonlyArray1<'py, u32>,
    pair_i: PyReadonlyArray1<'py, u32>,
    pair_j: PyReadonlyArray1<'py, u32>,
    pair_count: PyReadonlyArray1<'py, u32>,
    pair_mean_magnitude: PyReadonlyArray1<'py, f64>,
    resect_min_obs: usize,
    resect_accept_gate: f64,
    max_neighbors: usize,
    min_shared: u32,
    min_pair_correspondences: usize,
    min_h_inliers: usize,
    min_rotation_measurements: usize,
    rotation_threshold_deg: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let inputs = read_verify_inputs(
        &cluster_indexes,
        &image_indexes,
        &positions_xy,
        &points,
        &quaternions_wxyz,
        &translations,
        &posed_indexes,
        &pair_i,
        &pair_j,
        &pair_count,
        &pair_mean_magnitude,
    )?;
    let cam = camera.inner.clone();
    let options = VerifyOptions {
        resect_min_obs,
        resect_accept_gate,
        max_neighbors,
        min_shared,
        min_pair_correspondences,
        min_h_inliers,
        min_rotation_measurements,
        rotation_threshold_deg,
        seed,
    };
    let out = py.detach(move || {
        core_verify(
            &inputs.clusters,
            &inputs.images,
            &inputs.positions,
            &cam,
            &inputs.points,
            &inputs.quats,
            &inputs.trans,
            &inputs.posed_idx,
            &inputs.neighborhood,
            &options,
        )
    });
    verification_dict(py, &out.map_err(value_err)?)
}

/// Verify, then repair the flagged cameras (see
/// ``specs/core/geometry/pose-verification.md``).
///
/// Runs ``verify_poses``, then attempts a pose-only repair of each flagged
/// camera in ascending image order, initialized from its two nearest
/// registered neighbours. A repair is accepted only when the inlier fraction
/// reaches ``max(inlier_floor, before + inlier_margin)``; a camera that is
/// not repaired keeps its input pose bit for bit.
///
/// Args:
///     (all ``verify_poses`` arguments, plus:)
///     min_obs: Skip a flagged camera with fewer observations of valid
///         points than this (default 12).
///     inlier_floor: Absolute inlier-fraction floor a repair must reach
///         (default 0.10).
///     inlier_margin: Improvement margin over the pre-repair inlier
///         fraction (default 0.05).
///
/// Returns:
///     The ``verify_poses`` dict plus ``{"quaternions_wxyz" (n_posed, 4),
///     "translations" (n_posed, 3), "repaired" (n_posed,) bool,
///     "inlier_before" (n_posed,), "inlier_after" (n_posed,)}`` — the
///     inlier arrays are NaN where no repair was attempted.
///
/// Raises:
///     ValueError: For everything ``verify_poses`` raises it for, and when
///         ``inlier_floor`` is not between 0 and 1 or ``inlier_margin`` is
///         NaN.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cluster_indexes, image_indexes, positions_xy, camera, points, quaternions_wxyz, translations, posed_indexes, pair_i, pair_j, pair_count, pair_mean_magnitude, *, resect_min_obs=8, resect_accept_gate=0.30, max_neighbors=4, min_shared=50, min_pair_correspondences=30, min_h_inliers=20, min_rotation_measurements=2, rotation_threshold_deg=3.0, seed=0, min_obs=12, inlier_floor=0.10, inlier_margin=0.05))]
pub fn repair_poses<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    points: PyReadonlyArray2<'py, f64>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    posed_indexes: PyReadonlyArray1<'py, u32>,
    pair_i: PyReadonlyArray1<'py, u32>,
    pair_j: PyReadonlyArray1<'py, u32>,
    pair_count: PyReadonlyArray1<'py, u32>,
    pair_mean_magnitude: PyReadonlyArray1<'py, f64>,
    resect_min_obs: usize,
    resect_accept_gate: f64,
    max_neighbors: usize,
    min_shared: u32,
    min_pair_correspondences: usize,
    min_h_inliers: usize,
    min_rotation_measurements: usize,
    rotation_threshold_deg: f64,
    seed: u64,
    min_obs: usize,
    inlier_floor: f64,
    inlier_margin: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let inputs = read_verify_inputs(
        &cluster_indexes,
        &image_indexes,
        &positions_xy,
        &points,
        &quaternions_wxyz,
        &translations,
        &posed_indexes,
        &pair_i,
        &pair_j,
        &pair_count,
        &pair_mean_magnitude,
    )?;
    let cam = camera.inner.clone();
    let options = RepairOptions {
        verify: VerifyOptions {
            resect_min_obs,
            resect_accept_gate,
            max_neighbors,
            min_shared,
            min_pair_correspondences,
            min_h_inliers,
            min_rotation_measurements,
            rotation_threshold_deg,
            seed,
        },
        min_obs,
        inlier_floor,
        inlier_margin,
    };
    let out = py.detach(move || {
        core_repair(
            &inputs.clusters,
            &inputs.images,
            &inputs.positions,
            &cam,
            &inputs.points,
            &inputs.quats,
            &inputs.trans,
            &inputs.posed_idx,
            &inputs.neighborhood,
            &options,
        )
    });
    let out = out.map_err(value_err)?;

    let d = verification_dict(py, &out.verification)?;
    let q_rows: Vec<Vec<f64>> = out.quaternions_wxyz.iter().map(|q| q.to_vec()).collect();
    let t_rows: Vec<Vec<f64>> = out.translations.iter().map(|t| t.to_vec()).collect();
    d.set_item(
        "quaternions_wxyz",
        PyArray2::from_vec2(py, &q_rows)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
    )?;
    d.set_item(
        "translations",
        PyArray2::from_vec2(py, &t_rows)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
    )?;
    d.set_item("repaired", PyArray1::from_slice(py, &out.repaired))?;
    d.set_item(
        "inlier_before",
        PyArray1::from_slice(py, &out.inlier_before),
    )?;
    d.set_item("inlier_after", PyArray1::from_slice(py, &out.inlier_after))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(verify_poses, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(repair_poses, m)?)?;
    Ok(())
}
