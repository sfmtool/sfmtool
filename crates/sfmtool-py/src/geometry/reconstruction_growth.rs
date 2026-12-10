// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for reconstruction growth, the steps it is built from and batch
//! resection (``sfmtool._sfmtool.geometry.grow_reconstruction``,
//! ``count_observations_of_finite_points``, ``gather_image_correspondences``,
//! ``pose_inlier_fraction``, ``triangulate_unplaced_points`` and
//! ``resect_images_batch``; see ``specs/core/geometry/reconstruction-growth.md``
//! and the specs it links: ``grow-reconstruction.md``, ``growth-steps.md`` and
//! ``batch-resection.md``).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::batch_resection::{resect_images_batch as core_resect, ResectOptions};
use sfmtool_core::geometry::bundle_adjust::FreePointPolicy;
use sfmtool_core::geometry::reconstruction_growth::{
    count_observations_of_finite_points as core_count, gather_image_correspondences as core_gather,
    grow_reconstruction as core_grow, pose_inlier_fraction as core_pose_inlier_fraction,
    triangulate_unplaced_points as core_triangulate_unplaced, GrowError, GrowOptions,
};

use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{run, PyProgress, Watch};

/// A Python exception for a growth that returned no result:
/// `InterruptedError` for a cancellation, `ValueError` for refused input.
fn grow_err(e: GrowError) -> PyErr {
    let message = e.to_string();
    match e {
        GrowError::Cancelled => PyInterruptedError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// A float64 array of shape `(rows.len(), W)` holding `rows`.
pub(crate) fn rows_to_py<'py, const W: usize>(
    py: Python<'py>,
    rows: &[[f64; W]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    use numpy::PyArrayMethods;
    PyArray1::from_slice(py, rows.as_flattened()).reshape([rows.len(), W])
}

/// World-to-camera rotations from `(n, 4)` WXYZ rows, each normalised.
fn unit_quaternions(rows: &[[f64; 4]]) -> Vec<UnitQuaternion<f64>> {
    rows.iter()
        .map(|q| UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3])))
        .collect()
}

/// Validate an `(n, w)` float64 array and return its rows as fixed arrays.
pub(crate) fn read_rows<const W: usize>(
    arr: &PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<Vec<[f64; W]>> {
    if arr.shape()[1] != W {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape (n, {W}), got (n, {})",
            arr.shape()[1]
        )));
    }
    let flat = to_contiguous!(arr);
    Ok(flat
        .as_chunks::<W>()
        .0
        .iter()
        .map(|c| {
            let mut row = [0.0; W];
            row.copy_from_slice(c);
            row
        })
        .collect())
}

/// The world-to-camera rotations of `(n, 4)` WXYZ rows, a posed image's taken
/// as given rather than renormalised, as `triangulate_points` takes them, so a
/// caller holding a unit quaternion gets its own rotation; one that is not
/// unit within `1e-9` would scale every ray and is refused. The row of an
/// image that `posed` does not mark is not read, so it is not checked, and
/// stands as the identity.
pub(crate) fn posed_rotations(
    rows: &[[f64; 4]],
    posed: &[bool],
) -> PyResult<Vec<UnitQuaternion<f64>>> {
    let mut quats = Vec::with_capacity(rows.len());
    for (i, q) in rows.iter().enumerate() {
        if !posed.get(i).copied().unwrap_or(false) {
            quats.push(UnitQuaternion::identity());
            continue;
        }
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if !(n - 1.0).abs().le(&1e-9) {
            return Err(PyValueError::new_err(format!(
                "quaternions_wxyz[{i}] has norm {n}, which is not a rotation"
            )));
        }
        quats.push(UnitQuaternion::new_unchecked(Quaternion::new(
            q[0], q[1], q[2], q[3],
        )));
    }
    Ok(quats)
}

/// The observation arrays: cluster ids, image ids, and positions.
pub(crate) type Observations = (Vec<u32>, Vec<u32>, Vec<[f64; 2]>);

/// The observation arrays as the core functions take them, with
/// `positions_xy` checked to be `(n, 2)`. The core function they are passed
/// to checks that they are parallel and that the cluster ids do not
/// decrease.
pub(crate) fn read_observations(
    cluster_indexes: &PyReadonlyArray1<'_, u32>,
    image_indexes: &PyReadonlyArray1<'_, u32>,
    positions_xy: &PyReadonlyArray2<'_, f64>,
) -> PyResult<Observations> {
    let clusters = to_contiguous!(cluster_indexes).into_owned();
    let images = to_contiguous!(image_indexes).into_owned();
    let positions = read_rows::<2>(positions_xy, "positions_xy")?;
    Ok((clusters, images, positions))
}

/// Grow a seeded reconstruction to full registration
/// (see ``specs/core/geometry/grow-reconstruction.md``).
///
/// Registers the un-posed images of a cluster-track set against the seed
/// poses: next-best-view resection (RANSAC P3P polished by trimmed pose-only
/// refinement, covisible-neighbour inits as the fallback), incremental
/// triangulation, and bounded staged bundle adjustments, until no further
/// image clears its acceptance gate. Deferred images are re-armed by one
/// adjustment pass and then verified force-accept. A finishing adjustment
/// releases the shared focal (SIMPLE_PINHOLE) on a covisibility-spread
/// subset, followed by re-triangulation at the released focal. Poses are
/// world-to-camera in the canonical frame (the camera looks along −Z);
/// observations are full-pixel positions.
///
/// Args:
///     cluster_indexes: (n_obs,) uint32 cluster id per observation,
///         nondecreasing (each distinct cluster is a contiguous run).
///     image_indexes: (n_obs,) uint32 image id per observation.
///     positions_xy: (n_obs, 2) float64 full-pixel keypoint positions.
///     camera: Shared ``CameraIntrinsics``; growth runs at its focal.
///     quaternions_wxyz: (n_seed, 4) float64 seed world-to-camera rotations.
///     translations: (n_seed, 3) float64 seed world-to-camera translations.
///     posed_indexes: (n_seed,) uint32 image ids of the seed poses.
///     ba_window: Most-recently-posed cameras each growth adjustment refines
///         (registration order); 0 refines every posed camera (default 0).
///     anchor_every: Every ``anchor_every``-th growth adjustment refines a
///         covisibility-spread subset of all posed cameras (capped ~150)
///         instead of the frontier; 0 never anchors (default 0).
///     ba_cluster_cap: Restrict the adjustments to the best-``cap`` clusters
///         by span; 0 admits all (default 0).
///     min_obs: An image needs at least this many observations of valid
///         points to be a growth candidate; at least 1 (default 8).
///     accept_gate: Defer an image whose inlier fraction falls below
///         ``accept_gate ×`` the median accepted-so-far fraction; finite and
///         not negative (default 0.35).
///     seed: RANSAC seed; same inputs + seed give identical output
///         (default 0).
///     free_points_cross: Let each adjustment's storage decision store a
///         point whose rays give no depth as a direction, and one it stored so
///         as a position again (default True). ``False`` keeps every
///         triangulated point a position.
///     progress: A ``sfmtool.progress.Progress`` that receives a
///         ``Register images`` phase with the count of posed images, a
///         ``Growth adjustment`` phase per bundle adjustment and a
///         ``Finishing adjustment`` phase, each adjustment's rounds and
///         iterations under its phase. Cancelling it stops the growth. The
///         GIL is released while it runs.
///
/// Returns:
///     A dict ``{"quaternions_wxyz" (n_img, 4), "translations" (n_img, 3),
///     "posed" (n_img,) bool, "points" (n_clusters, 3) with NaN where never
///     triangulated, "point_at_infinity" (n_clusters,) bool, "focal" float,
///     "residual_norms" (n_obs,) with inf where invalid}``. A row of
///     ``points`` that ``point_at_infinity`` marks is a unit world-frame
///     direction; a resection reads positions only, so a caller passing
///     ``points`` on to ``resect_images_batch`` sets those rows to NaN.
///     Un-posed images carry the identity pose. Degenerate inputs (no seed
///     poses, no triangulable clusters, every image below ``min_obs``) return
///     the input state with empty growth, not an error.
///
/// Raises:
///     ValueError: When the arrays' shapes or lengths do not fit,
///         ``cluster_indexes`` decreases, the camera carries a rolling
///         shutter the projection cannot apply, ``accept_gate`` is negative
///         or not finite, or ``min_obs`` is 0.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: when ``progress`` was cancelled.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cluster_indexes, image_indexes, positions_xy, camera, quaternions_wxyz, translations, posed_indexes, *, ba_window=0, anchor_every=0, ba_cluster_cap=0, min_obs=8, accept_gate=0.35, seed=0, free_points_cross=true, progress=None))]
pub fn grow_reconstruction<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    posed_indexes: PyReadonlyArray1<'py, u32>,
    ba_window: usize,
    anchor_every: usize,
    ba_cluster_cap: usize,
    min_obs: usize,
    accept_gate: f64,
    seed: u64,
    free_points_cross: bool,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (clusters, images, positions) =
        read_observations(&cluster_indexes, &image_indexes, &positions_xy)?;
    let quats = read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?;
    let trans = read_rows::<3>(&translations, "translations")?;
    let posed_idx = to_contiguous!(posed_indexes).into_owned();

    let cam = camera.inner.clone();
    let options = GrowOptions {
        ba_window,
        anchor_every,
        ba_cluster_cap,
        min_obs,
        accept_gate,
        seed,
        free_points: FreePointPolicy {
            cross: free_points_cross,
        },
    };
    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_grow(
            &clusters, &images, &positions, &cam, &quats, &trans, &posed_idx, &options, progress,
        )
    })?
    .map_err(grow_err)?;

    let q_rows: Vec<Vec<f64>> = out.quaternions_wxyz.iter().map(|q| q.to_vec()).collect();
    let t_rows: Vec<Vec<f64>> = out.translations.iter().map(|t| t.to_vec()).collect();
    let p_rows: Vec<Vec<f64>> = out.points.iter().map(|p| p.to_vec()).collect();

    let d = PyDict::new(py);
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
    d.set_item("posed", PyArray1::from_slice(py, &out.posed))?;
    d.set_item(
        "points",
        PyArray2::from_vec2(py, &p_rows)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
    )?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_vec(py, out.point_at_infinity),
    )?;
    d.set_item("focal", out.focal)?;
    d.set_item("residual_norms", PyArray1::from_vec(py, out.residual_norms))?;
    Ok(d)
}

/// Pose-only resection of many images against fixed structure
/// (see ``specs/core/geometry/batch-resection.md``).
///
/// Each requested image is registered independently — no adjustment, no
/// cross-image coupling — and the images run in parallel. Per image: gather
/// its observations of clusters with a finite ``points`` row (below
/// ``min_obs``, skip), estimate by RANSAC P3P polished by trimmed pose-only
/// refinement on the consensus subset, and when the minimal estimate fails
/// fall back to trimmed refinement initialized from the poses of the image's
/// most-covisible registered neighbours (``posed_quaternions_wxyz`` /
/// ``posed_translations`` / ``posed_indexes``; without them the fallback is
/// unavailable). Score by the all-observation inlier fraction at 3 px;
/// accept at or above ``accept_gate``. Each image's RANSAC is seeded as a
/// pure function of ``(seed, image index)``, so the parallel execution is
/// deterministic and a one-image call matches its batch row bit for bit.
///
/// Args:
///     cluster_indexes: (n_obs,) uint32 cluster id per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image id per observation.
///     positions_xy: (n_obs, 2) float64 full-pixel keypoint positions.
///     camera: Shared ``CameraIntrinsics``.
///     points: (n_clusters, 3) float64 world points (NaN rows are invalid).
///     image_list: (m,) uint32 image ids to register.
///     posed_quaternions_wxyz: Optional (n_posed, 4) float64 rotations of
///         already-registered images, for the fallback inits.
///     posed_translations: Optional (n_posed, 3) float64 translations.
///     posed_indexes: Optional (n_posed,) uint32 image ids of the registered
///         poses.
///     min_obs: Skip an image with fewer observations of valid points than
///         this (default 8).
///     accept_gate: Accept an image at or above this all-observation inlier
///         fraction (default 0.30).
///     seed: Base RANSAC seed (default 0).
///
/// Returns:
///     A dict ``{"quaternions_wxyz" (m, 4), "translations" (m, 3),
///     "inlier_fractions" (m,), "accepted" (m,) bool}`` aligned with
///     ``image_list``; skipped or failed images carry the identity pose and
///     ``accepted = False``.
///
/// Raises:
///     ValueError: When the arrays' shapes or lengths do not fit,
///         ``cluster_indexes`` decreases or names a cluster ``points`` has
///         no row for, an image index is 2**23 (8,388,608) or more, some
///         but not all of the three ``posed_*`` arrays are given,
///         ``posed_indexes`` names an image twice, a registered pose is not
///         finite or its quaternion has zero norm, the camera carries a
///         rolling shutter the projection cannot apply, or ``accept_gate``
///         is not between 0 and 1. Also when an array with an entry per
///         image cannot be allocated: the call keeps 81 bytes for every
///         image index up to the largest it is given, 648 MiB at the bound.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cluster_indexes, image_indexes, positions_xy, camera, points, image_list, *, posed_quaternions_wxyz=None, posed_translations=None, posed_indexes=None, min_obs=8, accept_gate=0.30, seed=0))]
pub fn resect_images_batch<'py>(
    py: Python<'py>,
    cluster_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    positions_xy: PyReadonlyArray2<'py, f64>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    points: PyReadonlyArray2<'py, f64>,
    image_list: PyReadonlyArray1<'py, u32>,
    posed_quaternions_wxyz: Option<PyReadonlyArray2<'py, f64>>,
    posed_translations: Option<PyReadonlyArray2<'py, f64>>,
    posed_indexes: Option<PyReadonlyArray1<'py, u32>>,
    min_obs: usize,
    accept_gate: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let (clusters, images, positions) =
        read_observations(&cluster_indexes, &image_indexes, &positions_xy)?;
    let pts = read_rows::<3>(&points, "points")?;
    let img_list = to_contiguous!(image_list).into_owned();

    let posed_given = [
        posed_quaternions_wxyz.is_some(),
        posed_translations.is_some(),
        posed_indexes.is_some(),
    ];
    if posed_given.iter().any(|&g| g) && !posed_given.iter().all(|&g| g) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "posed_quaternions_wxyz, posed_translations, and posed_indexes must be \
             given together",
        ));
    }
    let posed_quats = match &posed_quaternions_wxyz {
        Some(a) => read_rows::<4>(a, "posed_quaternions_wxyz")?,
        None => Vec::new(),
    };
    let posed_trans = match &posed_translations {
        Some(a) => read_rows::<3>(a, "posed_translations")?,
        None => Vec::new(),
    };
    let posed_idx = match &posed_indexes {
        Some(a) => to_contiguous!(a).into_owned(),
        None => Vec::new(),
    };

    let cam = camera.inner.clone();
    let options = ResectOptions {
        min_obs,
        accept_gate,
        seed,
    };
    let out = py.detach(move || {
        core_resect(
            &clusters,
            &images,
            &positions,
            &cam,
            &pts,
            &img_list,
            &posed_quats,
            &posed_trans,
            &posed_idx,
            &options,
        )
    });
    let out = out.map_err(value_err)?;

    let q_rows: Vec<Vec<f64>> = out.quaternions_wxyz.iter().map(|q| q.to_vec()).collect();
    let t_rows: Vec<Vec<f64>> = out.translations.iter().map(|t| t.to_vec()).collect();
    let d = PyDict::new(py);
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
    d.set_item(
        "inlier_fractions",
        PyArray1::from_vec(py, out.inlier_fractions),
    )?;
    d.set_item("accepted", PyArray1::from_slice(py, &out.accepted))?;
    Ok(d)
}

/// Count, for each image, its observations of finite points
/// (see ``specs/core/geometry/growth-steps.md``).
///
/// An observation is counted when its point's ``points`` row is placed (its
/// first coordinate is finite, neither NaN nor infinite) and
/// ``point_at_infinity`` does not mark it a
/// direction: that is when the observation can stand as a 2D-3D
/// correspondence in a resection of its image. To choose the image to resect
/// next, pass the images that have no pose as ``images`` and take the image
/// with the largest count.
///
/// Args:
///     point_indexes: (n_obs,) uint32 point index per observation.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     points: (n_points, 3) float64 world points; a row whose first
///         coordinate is not finite (NaN or infinite) is unplaced.
///     image_count: The number of images, the length of the result, at most
///         2**27 (134,217,728), which is one GiB of counts. It is the one
///         size here that is a number rather than an array's length, so it
///         is bounded to keep a wrong value from asking for that memory.
///     point_at_infinity: Optional (n_points,) bool, the rows that are
///         directions. Without it no row is.
///     images: Optional (image_count,) bool, the images to count. An image
///         it leaves out has a count of 0. Without it every image is counted.
///
/// Returns:
///     (image_count,) int64 counts.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, an index
///         is not below its count, ``image_count`` is more than 2**27, or the
///         counts cannot be allocated.
#[pyfunction]
#[pyo3(signature = (point_indexes, image_indexes, points, image_count, *, point_at_infinity=None, images=None))]
pub fn count_observations_of_finite_points<'py>(
    py: Python<'py>,
    point_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    points: PyReadonlyArray2<'py, f64>,
    image_count: usize,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    images: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let point_idx = to_contiguous!(point_indexes);
    let image_idx = to_contiguous!(image_indexes);
    let pts = read_rows::<3>(&points, "points")?;
    let at_infinity = point_at_infinity.as_ref().map(|a| to_contiguous!(a));
    let images = images.as_ref().map(|a| to_contiguous!(a));
    let counts = core_count(
        &point_idx,
        &image_idx,
        &pts,
        at_infinity.as_deref(),
        images.as_deref(),
        image_count,
    )
    .map_err(value_err)?;
    let counts: Vec<i64> = counts.into_iter().map(|c| c as i64).collect();
    Ok(PyArray1::from_vec(py, counts))
}

/// Gather one image's 2D-3D correspondences: its observations of finite
/// points, each with its pixel and its point's position
/// (see ``specs/core/geometry/growth-steps.md``).
///
/// The ``uv`` and ``points`` it returns are what ``resect_pose`` and
/// ``pose_inlier_fraction`` take.
///
/// Args:
///     image: The image index.
///     point_indexes: (n_obs,) uint32 point index per observation.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     uv: (n_obs, 2) float64 observed pixels.
///     points: (n_points, 3) float64 world points; a row whose first
///         coordinate is not finite (NaN or infinite) is unplaced.
///     point_at_infinity: Optional (n_points,) bool, the rows that are
///         directions. Without it no row is.
///
/// Returns:
///     A dict ``{"observation_indexes" (m,) int64, "uv" (m, 2),
///     "points" (m, 3)}``: the image's observations whose point is placed
///     and not a direction, in ascending order of observation index. Empty
///     arrays when the image has none.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, or a point
///         index is not below the number of points.
#[pyfunction]
#[pyo3(signature = (image, point_indexes, image_indexes, uv, points, *, point_at_infinity=None))]
pub fn gather_image_correspondences<'py>(
    py: Python<'py>,
    image: u32,
    point_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    uv: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, PyDict>> {
    let point_idx = to_contiguous!(point_indexes);
    let image_idx = to_contiguous!(image_indexes);
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    let pts = read_rows::<3>(&points, "points")?;
    let at_infinity = point_at_infinity.as_ref().map(|a| to_contiguous!(a));
    let out = core_gather(
        image,
        &point_idx,
        &image_idx,
        &uv_rows,
        &pts,
        at_infinity.as_deref(),
    )
    .map_err(value_err)?;
    let rows: Vec<i64> = out.observation_indexes.iter().map(|&k| k as i64).collect();
    let d = PyDict::new(py);
    d.set_item("observation_indexes", PyArray1::from_vec(py, rows))?;
    d.set_item("uv", rows_to_py(py, &out.uv)?)?;
    d.set_item("points", rows_to_py(py, &out.points)?)?;
    Ok(d)
}

/// The fraction of 2D-3D correspondences that reproject within
/// ``threshold_px`` of their observed pixel under one world-to-camera pose
/// (see ``specs/core/geometry/growth-steps.md``).
///
/// A correspondence whose point is not finite, is behind the camera or is
/// outside the camera model's domain is counted and is not an inlier. At
/// 3 px this is the ``inlier_fraction`` ``resect_pose`` returns, for any
/// pose.
///
/// Args:
///     camera: ``CameraIntrinsics`` for the observations.
///     quaternion_wxyz: (4,) world-to-camera rotation (WXYZ), normalised
///         before use.
///     translation: (3,) world-to-camera translation.
///     uv: (N, 2) float64 observed pixels.
///     points: (N, 3) float64 world positions (canonical frame).
///     threshold_px: The inlier bound in pixels; a residual equal to it is
///         not an inlier.
///
/// Returns:
///     The fraction, 0.0 when there are no correspondences.
///
/// Raises:
///     ValueError: When an array has the wrong shape, ``uv`` and ``points``
///         differ in length, or the camera carries a rolling shutter the
///         projection cannot apply.
#[pyfunction]
pub fn pose_inlier_fraction(
    py: Python<'_>,
    camera: PyRef<'_, PyCameraIntrinsics>,
    quaternion_wxyz: [f64; 4],
    translation: [f64; 3],
    uv: PyReadonlyArray2<'_, f64>,
    points: PyReadonlyArray2<'_, f64>,
    threshold_px: f64,
) -> PyResult<f64> {
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    let pts = read_rows::<3>(&points, "points")?;
    let rotation = unit_quaternions(&[quaternion_wxyz])[0];
    let translation = Vector3::from(translation);
    let cam = camera.inner.clone();
    py.detach(move || {
        core_pose_inlier_fraction(&cam, &rotation, &translation, &uv_rows, &pts, threshold_px)
    })
    .map_err(value_err)
}

/// Triangulate the unplaced points that have two or more observations in
/// posed images, leaving every placed row as it is
/// (see ``specs/core/geometry/growth-steps.md``).
///
/// An unplaced point (a ``points`` row whose first coordinate is not finite:
/// NaN or infinite) is given the least-squares point of the rays of its
/// observations in posed images, with no cheirality, angle or reprojection
/// test; one with fewer than two such observations stays unplaced. Where
/// that solve gives no finite point, as with a posed image whose translation
/// is not finite, the row is written with values that are not finite and the
/// point stays unplaced. Use it after a resection,
/// where the new image gives more points a second view, and after a bundle
/// adjustment given a subset of the observations, which returns the points
/// outside that subset unplaced.
///
/// Args:
///     camera: ``CameraIntrinsics`` shared by every image.
///     point_indexes: (n_obs,) uint32 point index per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     uv: (n_obs, 2) float64 observed pixels.
///     quaternions_wxyz: (n_img, 4) float64 world-to-camera rotations
///         (WXYZ). A posed image's is used as given, not renormalised, as
///         ``triangulate_points`` uses it.
///     translations: (n_img, 3) float64 world-to-camera translations.
///     posed: (n_img,) bool, the images that are posed. The pose of any other
///         image is not read, so its row can hold anything.
///     points: (n_points, 3) float64 world points. Not modified.
///     point_at_infinity: Optional (n_points,) bool, the rows that are
///         directions. Not modified.
///
/// Returns:
///     A dict ``{"points" (n_points, 3), "point_at_infinity", "placed"}``:
///     a copy of ``points`` with the row written of each unplaced point
///     that has two or more observations in posed images, a copy of
///     ``point_at_infinity`` with the entries of those rows cleared (``None``
///     when it was not given), and how many points it placed: the rows that
///     were unplaced in ``points`` and are placed in the copy.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, an index is
///         not below its count, ``point_indexes`` decreases, a posed image's
///         quaternion is not unit within 1e-9, or the camera carries a
///         rolling shutter the projection cannot apply.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (camera, point_indexes, image_indexes, uv, quaternions_wxyz, translations, posed, points, *, point_at_infinity=None))]
pub fn triangulate_unplaced_points<'py>(
    py: Python<'py>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    point_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    uv: PyReadonlyArray2<'py, f64>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    posed: PyReadonlyArray1<'py, bool>,
    points: PyReadonlyArray2<'py, f64>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, PyDict>> {
    let point_idx = to_contiguous!(point_indexes).into_owned();
    let image_idx = to_contiguous!(image_indexes).into_owned();
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    let posed = to_contiguous!(posed).into_owned();
    let quat_rows = read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?;
    let quats = posed_rotations(&quat_rows, &posed)?;
    let trans: Vec<Vector3<f64>> = read_rows::<3>(&translations, "translations")?
        .into_iter()
        .map(Vector3::from)
        .collect();
    let mut pts = read_rows::<3>(&points, "points")?;
    let mut at_infinity = point_at_infinity
        .as_ref()
        .map(|a| to_contiguous!(a).into_owned());
    let cam = camera.inner.clone();
    let (placed, pts, at_infinity) = py
        .detach(move || {
            core_triangulate_unplaced(
                &cam,
                &point_idx,
                &image_idx,
                &uv_rows,
                &quats,
                &trans,
                &posed,
                &mut pts,
                at_infinity.as_deref_mut(),
            )
            .map(|placed| (placed, pts, at_infinity))
        })
        .map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("points", rows_to_py(py, &pts)?)?;
    d.set_item(
        "point_at_infinity",
        at_infinity.map(|flags| PyArray1::from_vec(py, flags)),
    )?;
    d.set_item("placed", placed)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(grow_reconstruction, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        count_observations_of_finite_points,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(gather_image_correspondences, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pose_inlier_fraction, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(triangulate_unplaced_points, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(resect_images_batch, m)?)?;
    Ok(())
}
