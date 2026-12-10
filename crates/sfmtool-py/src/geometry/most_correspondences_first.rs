// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the resection of images one at a time, the image with the
//! most correspondences first
//! (``sfmtool._sfmtool.geometry.resect_images_most_correspondences_first``;
//! see ``specs/core/geometry/most-correspondences-first-resection.md``).

use nalgebra::Vector3;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::reconstruction_growth::{
    resect_images_most_correspondences_first as core_resect, GrowthStepError,
    MostCorrespondencesFirstOptions,
};
use sfmtool_core::geometry::ResectPoseOptions;

use crate::geometry::reconstruction_growth::{posed_rotations, read_rows, rows_to_py};
use crate::geometry::PyCameraIntrinsics;
use crate::matching::covisibility::PyClusterCovisibility;
use crate::progress::{run, PyProgress, Watch};

/// The Python exception for a call that returned no result:
/// `InterruptedError` for a cancellation, `ValueError` for refused input.
fn resection_err(e: GrowthStepError) -> PyErr {
    let message = e.to_string();
    match e {
        GrowthStepError::Cancelled => PyInterruptedError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// Resect images one at a time against the points, the image with the most
/// correspondences first, triangulating the points each new pose places
/// (see ``specs/core/geometry/most-correspondences-first-resection.md``).
///
/// Each round counts the candidates' observations of finite points
/// (``count_observations_of_finite_points``), takes the candidate with the
/// largest count (the lowest index among ties) and stops when that count is
/// under ``min_correspondences``. It gathers the image's correspondences
/// (``gather_image_correspondences``) and resects them as ``resect_pose``
/// does, with the poses of the posed images that share the most points with
/// the image as the initial poses. A resection that gives no pose, or an
/// inlier fraction under ``accept_gate ×`` the median of the accepted
/// fractions (``accepted_inlier_fractions`` and this call's), rejects the
/// image, which is not tried again; otherwise the image is posed and the
/// unplaced points two or more posed images now see are triangulated
/// (``triangulate_unplaced_points``). The call stops when it has resected
/// ``max_resected`` images. A caller that adjusts between registrations
/// calls it with a limit, adjusts, and calls it again with the fractions it
/// has accepted.
///
/// Args:
///     camera: ``CameraIntrinsics`` shared by every image.
///     point_indexes: (n_obs,) uint32 point index per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     uv: (n_obs, 2) float64 observed pixels.
///     quaternions_wxyz: (n_img, 4) float64 world-to-camera rotations
///         (WXYZ). A posed image's is used as given, not renormalised, as
///         ``triangulate_unplaced_points`` uses it.
///     translations: (n_img, 3) float64 world-to-camera translations.
///     posed: (n_img,) bool, the images that are posed. The pose of any other
///         image is not read, so its row can hold anything.
///     points: (n_points, 3) float64 world points; a row whose first
///         coordinate is not finite (NaN or infinite) is unplaced.
///     point_at_infinity: Optional (n_points,) bool, the rows that are
///         directions. Without it no row is.
///     images: Optional (n_img,) bool, the candidates. Without it every
///         image that is not posed is one; a posed image never is.
///     accepted_inlier_fractions: Optional (m,) float64, the inlier fractions
///         the caller has accepted, each in ``0..=1``, which the gate's
///         median starts from. Without them the first resection is ungated.
///     covisibility: Optional ``sfmtool.matching.ClusterCovisibility`` over
///         the same images, which ranks the posed images whose poses a
///         resection refines from when RANSAC gives no usable consensus.
///         Without it that pose is the lowest-indexed posed image's.
///     min_correspondences: The call stops when the best candidate has fewer
///         correspondences than this (default 8).
///     accept_gate: The gate's multiple of the median accepted fraction,
///         finite and not negative (default 0.35).
///     max_resected: The call stops once it has resected this many images;
///         None for no limit (default None).
///     max_init_poses: The most posed images whose poses a resection refines
///         from; 0 for none (default 3).
///     min_consensus, seed, refine_on_consensus: each resection's options, as
///         ``resect_pose`` takes them; every image is resected with ``seed``
///         (defaults 12, 0, True).
///     progress: A ``sfmtool.progress.Progress`` that receives, after each
///         resected image, the count of posed images in the unit ``image``.
///         Cancelling it stops the call before the next candidate. The GIL is
///         released while it runs.
///
/// Returns:
///     A dict ``{"quaternions_wxyz" (n_img, 4), "translations" (n_img, 3),
///     "posed" (n_img,) bool, "points" (n_points, 3), "point_at_infinity",
///     "resected" (k,) int64, "inlier_fractions" (k,), "rejected" (r,)
///     int64, "limit_reached" bool}``. The arrays are new; no argument is
///     changed. The pose rows of the resected images are written and every
///     other row is as given; ``point_at_infinity`` is a copy with the
///     entries of the rows the triangulation wrote cleared (None when it was
///     not given). ``resected`` lists the images posed, in order, with their
///     inlier fractions; ``rejected`` the images tried and not posed, in
///     order; ``limit_reached`` is True when the call stopped at
///     ``max_resected`` and False when no candidate had
///     ``min_correspondences`` correspondences.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, an index is
///         not below its count, ``point_indexes`` decreases, a posed image's
///         quaternion is not unit within 1e-9 or its pose is not finite, the
///         camera carries a rolling shutter the projection cannot apply,
///         ``covisibility`` covers another number of images, ``accept_gate``
///         is negative or not finite, or an accepted fraction is not in
///         ``0..=1``.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: when ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    camera,
    point_indexes,
    image_indexes,
    uv,
    quaternions_wxyz,
    translations,
    posed,
    points,
    *,
    point_at_infinity=None,
    images=None,
    accepted_inlier_fractions=None,
    covisibility=None,
    min_correspondences=8,
    accept_gate=0.35,
    max_resected=None,
    max_init_poses=3,
    min_consensus=12,
    seed=0,
    refine_on_consensus=true,
    progress=None,
))]
pub fn resect_images_most_correspondences_first<'py>(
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
    images: Option<PyReadonlyArray1<'py, bool>>,
    accepted_inlier_fractions: Option<PyReadonlyArray1<'py, f64>>,
    covisibility: Option<PyRef<'py, PyClusterCovisibility>>,
    min_correspondences: usize,
    accept_gate: f64,
    max_resected: Option<usize>,
    max_init_poses: usize,
    min_consensus: usize,
    seed: u64,
    refine_on_consensus: bool,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let point_idx = to_contiguous!(point_indexes).into_owned();
    let image_idx = to_contiguous!(image_indexes).into_owned();
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    let mut posed = to_contiguous!(posed).into_owned();
    let mut quat_rows = read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?;
    let mut quats = posed_rotations(&quat_rows, &posed)?;
    let mut trans: Vec<Vector3<f64>> = read_rows::<3>(&translations, "translations")?
        .into_iter()
        .map(Vector3::from)
        .collect();
    let mut pts = read_rows::<3>(&points, "points")?;
    let mut at_infinity = point_at_infinity
        .as_ref()
        .map(|a| to_contiguous!(a).into_owned());
    let images = images.as_ref().map(|a| to_contiguous!(a).into_owned());
    let accepted = accepted_inlier_fractions
        .as_ref()
        .map(|a| to_contiguous!(a).into_owned())
        .unwrap_or_default();
    let covisibility = covisibility.as_ref().map(|c| c.inner());
    let cam = camera.inner.clone();
    let options = MostCorrespondencesFirstOptions {
        min_correspondences,
        accept_gate,
        max_resected,
        max_init_poses,
        resect_pose: ResectPoseOptions {
            min_consensus,
            seed,
            refine_on_consensus,
        },
    };
    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_resect(
            &cam,
            &point_idx,
            &image_idx,
            &uv_rows,
            images.as_deref(),
            &mut quats,
            &mut trans,
            &mut posed,
            &mut pts,
            at_infinity.as_deref_mut(),
            &accepted,
            covisibility,
            &options,
            progress,
        )
    })?
    .map_err(resection_err)?;

    // The rows of the images resected now are written; every other row is
    // the caller's, as given.
    let mut trans_rows: Vec<[f64; 3]> = read_rows::<3>(&translations, "translations")?;
    for &i in &out.resected {
        let i = i as usize;
        let q = quats[i].into_inner();
        quat_rows[i] = [q.w, q.i, q.j, q.k];
        trans_rows[i] = [trans[i].x, trans[i].y, trans[i].z];
    }
    let to_i64 = |images: &[u32]| images.iter().map(|&i| i as i64).collect::<Vec<i64>>();
    let d = PyDict::new(py);
    d.set_item("quaternions_wxyz", rows_to_py(py, &quat_rows)?)?;
    d.set_item("translations", rows_to_py(py, &trans_rows)?)?;
    d.set_item("posed", PyArray1::from_vec(py, posed))?;
    d.set_item("points", rows_to_py(py, &pts)?)?;
    d.set_item(
        "point_at_infinity",
        at_infinity.map(|flags| PyArray1::from_vec(py, flags)),
    )?;
    d.set_item("resected", PyArray1::from_vec(py, to_i64(&out.resected)))?;
    d.set_item(
        "inlier_fractions",
        PyArray1::from_vec(py, out.inlier_fractions),
    )?;
    d.set_item("rejected", PyArray1::from_vec(py, to_i64(&out.rejected)))?;
    d.set_item("limit_reached", out.limit_reached)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(
        resect_images_most_correspondences_first,
        m
    )?)?;
    Ok(())
}
