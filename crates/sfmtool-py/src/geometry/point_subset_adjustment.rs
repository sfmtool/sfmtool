// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the adjustment step of a growth loop
//! (``sfmtool._sfmtool.geometry.bundle_adjust_point_subset``; see
//! ``specs/core/geometry/reconstruction-growth.md`` § "The adjustment step").

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::bundle_adjust::{BaSchedule, CameraRelease, FreePointPolicy};
use sfmtool_core::geometry::reconstruction_growth::{
    bundle_adjust_point_subset as core_bundle_adjust_point_subset, PointSubsetAdjustment,
    PointSubsetAdjustmentError, PointSubsetAdjustmentOptions,
};
use sfmtool_core::reconstruction::point_subset::DEFAULT_MIN_OBSERVATIONS_PER_IMAGE;

use crate::geometry::bundle_adjust::free_point_decision_to_py;
use crate::geometry::reconstruction_growth::{read_rows, rows_to_py};
use crate::geometry::PyCameraIntrinsics;
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::point_subset::order_and_options;

/// The Python exception for an adjustment that returned no result:
/// `InterruptedError` for a cancellation, `ValueError` for refused input.
pub(crate) fn adjustment_err(e: PointSubsetAdjustmentError) -> PyErr {
    let message = e.to_string();
    match e {
        PointSubsetAdjustmentError::Cancelled => PyInterruptedError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// Choose a bundle adjustment's observations as a point subset, adjust the
/// poses, the points and the released camera parameters over them, and count
/// the inliers (see ``specs/core/geometry/reconstruction-growth.md`` § "The
/// adjustment step").
///
/// The adjustment is given the point subset
/// (``sfmtool.reconstruction.select_point_subset_of_tracks``) of the
/// candidate observations whose point is placed: a ``points`` row whose first
/// coordinate is finite. It refines the poses of the images and the rows of
/// the points those observations name. Every other pose comes back as it was.
/// Every other point row comes back unplaced (NaN) once a second round of
/// the schedule has run, for ``triangulate_unplaced_points`` to fill, and as
/// it went in after a one-round schedule or a first round that exits
/// degenerate.
///
/// The inlier fraction is the count of adjusted observations whose residual
/// norm is below ``inlier_px``, over ``inlier_denominator``: how many
/// observations the same selection keeps with every candidate's point
/// counted as placed and ``min_track_length=1``. That count reads no point
/// and no pose, so the fractions of adjustments at different focals, or from
/// different triangulations, of the same observations compare.
///
/// Args:
///     camera: ``CameraIntrinsics`` shared by every image.
///     point_indexes: (n_obs,) uint32 point index per observation,
///         nondecreasing over the candidates.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     uv: (n_obs, 2) float64 observed pixels.
///     quaternions_wxyz: (n_img, 4) float64 world-to-camera rotations (WXYZ),
///         each normalised before use, as ``bundle_adjust`` normalises it.
///     translations: (n_img, 3) float64 world-to-camera translations.
///     points: (n_points, 3) float64 world points; a row whose first
///         coordinate is not finite (NaN or infinite) is unplaced.
///     point_at_infinity: Optional (n_points,) bool, the rows that are
///         directions. Without it no row is.
///     candidates: Optional (n_obs,) bool, the observations the adjustment
///         may be given and the denominator counts. Without it every
///         observation is one. An index of an observation that is not a
///         candidate is not read.
///     max_points, max_observations_per_image, min_observations_per_image,
///         min_track_length, order, seed, rank, images: the selection, as in
///         ``select_point_subset_of_tracks``. ``images`` marks the images to
///         adjust: pass the posed ones. ``order="spread"`` is refused, since
///         an unplaced point has no position to spread by.
///     opt_f: Release the focal (default False).
///     opt_distortion: Release the lens distortion: ``k1`` on
///         SIMPLE_RADIAL_FISHEYE, the radial spline on SFMTOOL_FISHEYE and
///         SFMTOOL_PINHOLE (default False).
///     opt_pp: Release the principal point (default False).
///     free_points_cross: Let the adjustment's storage decision store a
///         point as a direction, and a direction as a position (default
///         True). ``False`` keeps every point in the representation it is
///         handed in.
///     schedule: [(trim_px, loss_scale), ...] staged rounds; ``None`` for
///         [(50, 5), (12, 2), (4, 1)].
///     max_iters: LM iteration budget per round (default 60).
///     min_track: Trim survivors a point needs to stay in a round (default 2).
///     min_obs: Below this many trim survivors a round exits degenerate: the
///         state passes through and every residual norm is +inf (default 12).
///     inlier_px: The inlier bound in pixels; a residual norm equal to it is
///         not an inlier (default 3.0).
///     progress: A ``sfmtool.progress.Progress`` that receives the phases
///         ``Select reference observations``, ``Select observations`` and
///         ``Adjust poses and points``, with the selection's and the
///         adjustment's own phases under them. Cancelling it stops the call.
///         The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"camera", "quaternions_wxyz" (n_img, 4), "translations"
///     (n_img, 3), "points" (n_points, 3), "point_at_infinity" (n_points,)
///     bool, "observation_in_adjustment" (n_obs,) bool, "residual_norms"
///     (n_obs,), "inlier_count", "inlier_denominator", "inlier_fraction",
///     "free_point_decision"}``. The arrays are new; no argument is changed.
///     ``camera`` is the input camera with its released parameters replaced
///     by the solved ones. ``point_at_infinity`` is True where the returned
///     row is a unit direction. ``residual_norms`` holds +inf for an
///     observation the adjustment was not given, and for one whose point is
///     unplaced, behind the camera or outside the camera model's domain.
///     ``free_point_decision`` is as ``bundle_adjust`` returns it.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, a candidate's
///         index is not below its count, the candidates' ``point_indexes``
///         decrease, the selection's arguments are ones
///         ``select_point_subset_of_tracks`` refuses, ``schedule`` is empty or
///         holds a trim or loss scale that is not usable, ``inlier_px`` is
///         not positive, a release is one the camera's model cannot take, or
///         the camera carries a rolling shutter the projection cannot apply.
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
    points,
    *,
    point_at_infinity = None,
    candidates = None,
    max_points = None,
    max_observations_per_image = None,
    min_observations_per_image = DEFAULT_MIN_OBSERVATIONS_PER_IMAGE,
    min_track_length = 2,
    order = "random",
    seed = 0,
    rank = None,
    images = None,
    opt_f = false,
    opt_distortion = false,
    opt_pp = false,
    free_points_cross = true,
    schedule = None,
    max_iters = 60,
    min_track = 2,
    min_obs = 12,
    inlier_px = 3.0,
    progress = None,
))]
pub fn bundle_adjust_point_subset<'py>(
    py: Python<'py>,
    camera: PyRef<'py, PyCameraIntrinsics>,
    point_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    uv: PyReadonlyArray2<'py, f64>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    candidates: Option<PyReadonlyArray1<'py, bool>>,
    max_points: Option<usize>,
    max_observations_per_image: Option<usize>,
    min_observations_per_image: usize,
    min_track_length: usize,
    order: &str,
    seed: u64,
    rank: Option<PyReadonlyArray1<'py, f64>>,
    images: Option<PyReadonlyArray1<'py, bool>>,
    opt_f: bool,
    opt_distortion: bool,
    opt_pp: bool,
    free_points_cross: bool,
    schedule: Option<Vec<(f64, f64)>>,
    max_iters: usize,
    min_track: usize,
    min_obs: usize,
    inlier_px: f64,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (order, subset) = order_and_options(
        max_points,
        max_observations_per_image,
        min_observations_per_image,
        min_track_length,
        order,
        seed,
        rank,
        images,
    )?;
    let point_idx = to_contiguous!(point_indexes).into_owned();
    let image_idx = to_contiguous!(image_indexes).into_owned();
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    // Normalised, as `bundle_adjust` normalises its rotations, so that the
    // two bindings solve from the same bits.
    let mut quats: Vec<UnitQuaternion<f64>> =
        read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?
            .iter()
            .map(|q| UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3])))
            .collect();
    let mut trans: Vec<Vector3<f64>> = read_rows::<3>(&translations, "translations")?
        .into_iter()
        .map(Vector3::from)
        .collect();
    let mut pts = read_rows::<3>(&points, "points")?;
    let at_infinity = point_at_infinity
        .as_ref()
        .map(|a| to_contiguous!(a).into_owned());
    let candidates = candidates.as_ref().map(|a| to_contiguous!(a).into_owned());
    let stages: Option<Vec<BaSchedule>> = schedule.map(|rounds| {
        rounds
            .into_iter()
            .map(|(trim_px, loss_scale)| BaSchedule {
                trim_px,
                loss_scale,
            })
            .collect()
    });
    let cam = camera.inner.clone();

    let (out, quats, trans, pts) =
        run(py, progress.as_deref(), Watch::AtEvents, move |progress| {
            let defaults = PointSubsetAdjustmentOptions::default();
            let options = PointSubsetAdjustmentOptions {
                release: CameraRelease {
                    focal: opt_f,
                    distortion: opt_distortion,
                    principal_point: opt_pp,
                    ..CameraRelease::HELD
                },
                free_points: FreePointPolicy {
                    cross: free_points_cross,
                },
                schedule: stages.as_deref().unwrap_or(defaults.schedule),
                max_iters,
                min_track,
                min_obs,
                inlier_px,
            };
            let out = core_bundle_adjust_point_subset(
                &cam,
                &point_idx,
                &image_idx,
                &uv_rows,
                candidates.as_deref(),
                &mut quats,
                &mut trans,
                &mut pts,
                at_infinity.as_deref(),
                &order,
                &subset,
                &options,
                progress,
            );
            (out, quats, trans, pts)
        })?;
    let out = out.map_err(adjustment_err)?;
    adjustment_to_py(py, out, &quats, &trans, &pts)
}

/// The dict both adjustment bindings return for one adjustment: its camera,
/// the poses and points it ended with, and its score.
pub(crate) fn adjustment_to_py<'py>(
    py: Python<'py>,
    out: PointSubsetAdjustment,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    pts: &[[f64; 3]],
) -> PyResult<Bound<'py, PyDict>> {
    let q_rows: Vec<[f64; 4]> = quats
        .iter()
        .map(|q| {
            let q = q.into_inner();
            [q.w, q.i, q.j, q.k]
        })
        .collect();
    let t_rows: Vec<[f64; 3]> = trans.iter().map(|t| [t.x, t.y, t.z]).collect();
    let d = PyDict::new(py);
    d.set_item("camera", PyCameraIntrinsics { inner: out.camera })?;
    d.set_item("quaternions_wxyz", rows_to_py(py, &q_rows)?)?;
    d.set_item("translations", rows_to_py(py, &t_rows)?)?;
    d.set_item("points", rows_to_py(py, pts)?)?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_vec(py, out.point_at_infinity),
    )?;
    d.set_item(
        "observation_in_adjustment",
        PyArray1::from_vec(py, out.observation_in_adjustment),
    )?;
    d.set_item("residual_norms", PyArray1::from_vec(py, out.residual_norms))?;
    d.set_item("inlier_count", out.inlier_count)?;
    d.set_item("inlier_denominator", out.inlier_denominator)?;
    d.set_item("inlier_fraction", out.inlier_fraction)?;
    d.set_item(
        "free_point_decision",
        free_point_decision_to_py(py, out.free_point_decision.as_ref())?,
    )?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust_point_subset, m)?)?;
    Ok(())
}
