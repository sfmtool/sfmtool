// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the adjustment step at several focal lengths
//! (``sfmtool._sfmtool.geometry.bundle_adjust_point_subset_at_focals``; see
//! ``specs/core/geometry/point-subset-adjustment.md`` § "The adjustment step at
//! several focals").

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use sfmtool_core::geometry::bundle_adjust::{BaSchedule, CameraRelease, FreePointPolicy};
use sfmtool_core::geometry::reconstruction_growth::{
    bundle_adjust_point_subset_at_focals as core_bundle_adjust_point_subset_at_focals,
    PointSubsetAdjustmentAtFocalsError, PointSubsetAdjustmentOptions,
};
use sfmtool_core::reconstruction::point_subset::DEFAULT_MIN_OBSERVATIONS_PER_IMAGE;
use sfmtool_core::CameraIntrinsics;

use crate::geometry::point_subset_adjustment::{adjustment_err, adjustment_to_py};
use crate::geometry::reconstruction_growth::read_rows;
use crate::geometry::PyCameraIntrinsics;
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::point_subset::order_and_options;

/// Run the adjustment step from the same poses at each of several focal
/// lengths (see ``specs/core/geometry/point-subset-adjustment.md`` § "The
/// adjustment step at several focals").
///
/// ``quaternions_wxyz`` and ``translations`` are poses solved under
/// ``reference_camera``. For each camera of ``cameras``, independently of the
/// others: every translation is multiplied by the camera's focal over the
/// reference camera's, the rotations kept; every point is triangulated from
/// its observations in the posed images through the camera, as
/// ``sfmtool.reconstruction.triangulate_points`` does in its observation form
/// with every rule off, a point with fewer than two such observations being
/// unplaced; and ``bundle_adjust_point_subset`` runs on those poses and
/// points. The posed images are the ones ``images`` marks, and every image
/// without it.
///
/// A result is, bit for bit, what those calls give when made one after the
/// other for that camera alone: ``translations * (f / f_reference)``,
/// ``triangulate_points`` on the rows of the posed images, and
/// ``bundle_adjust_point_subset``. The cameras are evaluated in parallel, and
/// a camera's result does not depend on the other cameras or on the number of
/// threads. ``inlier_denominator`` is the same in every result, so the
/// ``inlier_fraction`` values compare.
///
/// The function takes no points. Each point is estimated again at each
/// focal, as a position; one ends as a direction only where the adjustment's
/// storage decision (``free_points_cross``) stores it as one.
///
/// Memory grows with ``point_count``, the caller's number, and not with the
/// observations: evaluating one camera takes about 500 bytes per point, the
/// cameras are evaluated in parallel, and every result is held until the call
/// returns. So ``point_count`` is at most 2**21 (2,097,152), about 1 GiB for
/// one camera, and ``point_count * len(cameras)`` at most 2**23 (8,388,608),
/// about 4 GiB for the call. The two bound what the call asks for. They do
/// not make an allocation failure impossible: on a machine with less memory
/// a call within them can still end the process.
///
/// Args:
///     cameras: Sequence of ``CameraIntrinsics``, the camera at each focal to
///         evaluate. Only the focal is compared with the reference camera's;
///         every other parameter is the caller's, and is what the points are
///         triangulated and adjusted through.
///     reference_camera: The ``CameraIntrinsics`` the poses were solved
///         under. Only its focal is read.
///     point_indexes: (n_obs,) uint32 point index per observation,
///         nondecreasing.
///     image_indexes: (n_obs,) uint32 image index per observation.
///     uv: (n_obs, 2) float64 observed pixels.
///     quaternions_wxyz: (n_img, 4) float64 world-to-camera rotations (WXYZ).
///         The triangulation uses a posed image's as given, as
///         ``triangulate_points`` does, and the adjustment starts from each
///         normalised, as ``bundle_adjust_point_subset`` does.
///     translations: (n_img, 3) float64 world-to-camera translations.
///     point_count: How many points the observations index. Pass the number
///         of points, not a larger one: every point costs memory whether or
///         not an observation names it.
///     max_points, max_observations_per_image, min_observations_per_image,
///         min_track_length, order, seed, rank, images: the selection, as in
///         ``bundle_adjust_point_subset``. ``images`` marks the posed images.
///     opt_f, opt_distortion, opt_pp, free_points_cross, schedule, max_iters,
///         min_track, min_obs, inlier_px: the adjustment, as in
///         ``bundle_adjust_point_subset``, with the same defaults.
///     progress: A ``sfmtool.progress.Progress`` that receives the phases
///         ``Select reference observations`` and ``Adjust at each focal``,
///         the second with a count of the focals finished. The adjustments
///         run in parallel and report no phases of their own. Cancelling it
///         stops the call. The GIL is released while it runs, and Ctrl+C is
///         answered within about 50 ms.
///
/// Returns:
///     A list with one dict per camera, in the order of ``cameras``: the dict
///     ``bundle_adjust_point_subset`` returns for the adjustment at that
///     focal, and ``"translation_scale"``, the number its translations were
///     multiplied by. The arrays are new; no argument is changed.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, a posed
///         image's quaternion is not unit within 1e-9, a camera's focal over
///         the reference camera's is not a positive finite number, a camera
///         with two focals has two different ratios, ``point_count`` is above
///         2**21, ``point_count * len(cameras)`` is above 2**23, the rows of
///         a camera's points cannot be allocated, or an argument is one
///         ``bundle_adjust_point_subset`` refuses.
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
    cameras,
    reference_camera,
    point_indexes,
    image_indexes,
    uv,
    quaternions_wxyz,
    translations,
    point_count,
    *,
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
pub fn bundle_adjust_point_subset_at_focals<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    reference_camera: PyRef<'py, PyCameraIntrinsics>,
    point_indexes: PyReadonlyArray1<'py, u32>,
    image_indexes: PyReadonlyArray1<'py, u32>,
    uv: PyReadonlyArray2<'py, f64>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    point_count: usize,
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
) -> PyResult<Bound<'py, PyList>> {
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
    // The rotations are handed over as given rather than normalised, as
    // `triangulate_points` takes them: core triangulates with them as they
    // are and normalises each before the adjustment. A posed image's must be
    // a rotation, since one that is not unit would scale every ray; the row
    // of an image that is not posed is not triangulated with, so it is not
    // checked. Flags of the wrong length are core's to refuse.
    let quat_rows = read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?;
    let flags = subset
        .images
        .as_deref()
        .filter(|flags| flags.len() == quat_rows.len());
    for (i, q) in quat_rows.iter().enumerate() {
        if !flags.is_none_or(|flags| flags[i]) {
            continue;
        }
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if !(n - 1.0).abs().le(&1e-9) {
            return Err(PyValueError::new_err(format!(
                "quaternions_wxyz[{i}] has norm {n}, which is not a rotation"
            )));
        }
    }
    let quats: Vec<UnitQuaternion<f64>> = quat_rows
        .iter()
        .map(|q| UnitQuaternion::new_unchecked(Quaternion::new(q[0], q[1], q[2], q[3])))
        .collect();
    let trans: Vec<Vector3<f64>> = read_rows::<3>(&translations, "translations")?
        .into_iter()
        .map(Vector3::from)
        .collect();
    let stages: Option<Vec<BaSchedule>> = schedule.map(|rounds| {
        rounds
            .into_iter()
            .map(|(trim_px, loss_scale)| BaSchedule {
                trim_px,
                loss_scale,
            })
            .collect()
    });
    let cams: Vec<CameraIntrinsics> = cameras.iter().map(|c| c.inner.clone()).collect();
    let reference = reference_camera.inner.clone();

    // The focals are adjusted on the rayon pool, whose workers run no signal
    // handler, so the calling thread watches for Ctrl+C.
    let out = run(py, progress.as_deref(), Watch::Polled, move |progress| {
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
        core_bundle_adjust_point_subset_at_focals(
            &cams,
            &reference,
            &point_idx,
            &image_idx,
            &uv_rows,
            &quats,
            &trans,
            point_count,
            &order,
            &subset,
            &options,
            progress,
        )
    })?;
    let out = out.map_err(|e| match e {
        PointSubsetAdjustmentAtFocalsError::Adjustment(e) => adjustment_err(e),
        other => PyValueError::new_err(other.to_string()),
    })?;

    let list = PyList::empty(py);
    for at_focal in out {
        let d = adjustment_to_py(
            py,
            at_focal.adjustment,
            &at_focal.quaternions,
            &at_focal.translations,
            &at_focal.points,
        )?;
        d.set_item("translation_scale", at_focal.translation_scale)?;
        list.append(d)?;
    }
    Ok(list)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(
        bundle_adjust_point_subset_at_focals,
        m
    )?)?;
    Ok(())
}
