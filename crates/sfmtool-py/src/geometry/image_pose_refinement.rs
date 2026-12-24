// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the pose-only refinement of many images against fixed points,
//! `refine_image_poses` (`specs/core/geometry/image-pose-refinement.md`).

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::geometry::{
    refine_image_poses as core_refine_image_poses, ImagePoseRefinement, ImagePoseRefinementEnd,
    ImagePoseRefinementOptions,
};
use sfmtool_core::progress::Cancelled;

use crate::geometry::bundle_adjust::{read_cameras, read_mask, read_scene, SceneArgs};
use crate::geometry::reconstruction_growth::rows_to_py;
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{cancelled_err, run, PyProgress, Watch};

/// The name an image's refinement ended under.
fn end_name(end: ImagePoseRefinementEnd) -> &'static str {
    match end {
        ImagePoseRefinementEnd::Fitting => "fitting",
        ImagePoseRefinementEnd::Stuck => "stuck",
        ImagePoseRefinementEnd::NotConverged => "not_converged",
        ImagePoseRefinementEnd::Unconstrained => "unconstrained",
        ImagePoseRefinementEnd::Cancelled => "cancelled",
    }
}

/// One dict per image refined, in the order of `images`.
pub(crate) fn report_to_py<'py>(
    py: Python<'py>,
    report: &[ImagePoseRefinement],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for r in report {
        let d = PyDict::new(py);
        d.set_item("image", r.image)?;
        d.set_item("end", end_name(r.end))?;
        d.set_item("iterations", r.iterations)?;
        d.set_item("evaluations", r.evaluations)?;
        d.set_item("observations", r.observations)?;
        d.set_item(
            "observations_of_finite_points",
            r.observations_of_finite_points,
        )?;
        d.set_item("used", r.used)?;
        d.set_item("down_weighted", r.down_weighted)?;
        d.set_item("set_aside", r.set_aside)?;
        d.set_item("inliers_before", r.inliers_before)?;
        d.set_item("inliers_after", r.inliers_after)?;
        d.set_item("start_cost", r.start_cost)?;
        d.set_item("cost", r.cost)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Refine the poses of the images ``images`` names against the points, which
/// do not move, each image from the pose it has and independently of every
/// other, in parallel (``specs/core/geometry/image-pose-refinement.md``).
///
/// Each image's pose is solved by Levenberg–Marquardt through its camera with
/// its own adjustment applied, rolling shutter included, under the bundle
/// adjuster's soft-L1 loss at each scale of ``loss_scale_sigmas`` times
/// ``sigma_px`` in turn; then the observations over ``set_aside_sigmas``
/// times ``sigma_px`` are set aside, those set aside under
/// ``readmit_sigmas`` times it taken back, and the last scale's solve run
/// again, at most ``max_set_aside_rounds`` times. An image with fewer than
/// ``min_observations`` observations of finite points is not refined.
///
/// Args:
///     cameras, image_camera, quaternions_wxyz, translations, points, uv,
///         obs_image, obs_point: As ``bundle_adjust_solve``. A row of
///         ``points`` that is not finite is not placed, and its observations
///         are not read.
///     images: (n,) uint32 indexes of the images to refine, each once.
///     sigma_px: The per-axis noise level σ every bound is in units of, such
///         as the capture's σ that ``median_noise`` measures after the solve
///         that placed the points. Positive and finite.
///     point_at_infinity, image_adjustments,
///         image_radial_bspline_adjustments, image_rolling_shutter_rates,
///         rolling_shutter_scanlines: As ``bundle_adjust_solve``.
///     loss_scale_sigmas: The loss scales, in units of σ, of the solves run
///         one after another (default ``[40, 16, 8]``, the passes').
///     set_aside_sigmas: The set-aside bound in units of σ (default 5).
///     readmit_sigmas: The bound under which a set-aside observation is taken
///         back (default 4; at most ``set_aside_sigmas``).
///     max_set_aside_rounds: The most set-aside tests (default 3).
///     inlier_sigmas: The bound the inlier counts and the stuck test read,
///         in units of σ (default 5).
///     stuck_fraction: The share of an image's observations within
///         ``inlier_sigmas`` σ under which a converged refinement is stuck
///         (default 0.5).
///     max_iters: Each solve's iteration budget (default 50).
///     min_observations: The fewest observations of finite points an image is
///         refined from (default 6; at least 3).
///     progress: A ``sfmtool.progress.Progress`` that receives the phase
///         ``Refine image poses`` with a count of the images done.
///         Cancelling it stops the call. The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"quaternions_wxyz" (n_img, 4), "translations" (n_img, 3),
///     "refined"}``: the poses, each refined image's new and every other as
///     given, and one dict per entry of ``images``, in that order, of
///     ``image``, ``end`` (``"fitting"``, ``"stuck"``,
///     ``"not_converged"``, ``"unconstrained"`` or ``"cancelled"``),
///     ``iterations``, ``evaluations``, ``observations``,
///     ``observations_of_finite_points``, ``used``, ``down_weighted``,
///     ``set_aside``, ``inliers_before``, ``inliers_after``, ``start_cost``
///     and ``cost``. No argument is changed.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, cameras ``bundle_adjust_solve`` would refuse,
///         an image named twice in ``images``, an image to refine whose
///         start pose is not finite, a ``sigma_px`` that is not positive and
///         finite, and a setting outside its range.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[pyo3(signature = (
    cameras,
    image_camera,
    quaternions_wxyz,
    translations,
    points,
    uv,
    obs_image,
    obs_point,
    images,
    sigma_px,
    *,
    point_at_infinity = None,
    image_adjustments = None,
    image_radial_bspline_adjustments = None,
    image_rolling_shutter_rates = None,
    rolling_shutter_scanlines = None,
    loss_scale_sigmas = ImagePoseRefinementOptions::default().loss_scale_sigmas,
    set_aside_sigmas = ImagePoseRefinementOptions::default().set_aside_sigmas,
    readmit_sigmas = ImagePoseRefinementOptions::default().readmit_sigmas,
    max_set_aside_rounds = ImagePoseRefinementOptions::default().max_set_aside_rounds,
    inlier_sigmas = ImagePoseRefinementOptions::default().inlier_sigmas,
    stuck_fraction = ImagePoseRefinementOptions::default().stuck_fraction,
    max_iters = ImagePoseRefinementOptions::default().max_iters,
    min_observations = ImagePoseRefinementOptions::default().min_observations,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn refine_image_poses<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    images: PyReadonlyArray1<'py, u32>,
    sigma_px: f64,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    loss_scale_sigmas: Vec<f64>,
    set_aside_sigmas: f64,
    readmit_sigmas: f64,
    max_set_aside_rounds: usize,
    inlier_sigmas: f64,
    stuck_fraction: f64,
    max_iters: usize,
    min_observations: usize,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let SceneArgs {
        mut quats,
        mut trans,
        points: pts,
        uv: uv_rows,
        obs_image: oi,
        obs_point: op,
    } = read_scene(
        &quaternions_wxyz,
        &translations,
        &points,
        &uv,
        &obs_image,
        &obs_point,
    )?;
    let cams = read_cameras(
        &cameras,
        &image_camera,
        image_adjustments.as_ref(),
        image_radial_bspline_adjustments.as_ref(),
        image_rolling_shutter_rates.as_ref(),
        rolling_shutter_scanlines.as_deref(),
        quats.len(),
        None,
    )?;
    let at_infinity = read_mask(
        point_at_infinity.as_ref(),
        "point_at_infinity",
        "n_pt",
        pts.len(),
    )?;
    let images = to_contiguous!(images).into_owned();
    let options = ImagePoseRefinementOptions {
        loss_scale_sigmas,
        set_aside_sigmas,
        readmit_sigmas,
        max_set_aside_rounds,
        inlier_sigmas,
        stuck_fraction,
        max_iters,
        min_observations,
    };

    let (out, cancelled) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let out = core_refine_image_poses(
            &cams.ba_cameras(None),
            &mut quats,
            &mut trans,
            &pts,
            at_infinity.as_deref(),
            &uv_rows,
            &oi,
            &op,
            &images,
            sigma_px,
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let refined = out.map_err(value_err)?;
    if cancelled {
        return Err(cancelled_err(Cancelled));
    }
    // The rows as given, with a refined image's new pose over its row, so an
    // image not refined comes back bit for bit rather than through the
    // quaternion's normalization.
    let mut q_rows: Vec<[f64; 4]> = quaternions_wxyz
        .as_array()
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect();
    let mut t_rows: Vec<[f64; 3]> = translations
        .as_array()
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect();
    for r in &refined {
        if matches!(
            r.end,
            ImagePoseRefinementEnd::Fitting
                | ImagePoseRefinementEnd::Stuck
                | ImagePoseRefinementEnd::NotConverged
        ) {
            let q = quats[r.image].into_inner();
            let t = trans[r.image];
            q_rows[r.image] = [q.w, q.i, q.j, q.k];
            t_rows[r.image] = [t.x, t.y, t.z];
        }
    }
    let d = PyDict::new(py);
    d.set_item("quaternions_wxyz", rows_to_py(py, &q_rows)?)?;
    d.set_item("translations", rows_to_py(py, &t_rows)?)?;
    d.set_item("refined", report_to_py(py, &refined)?)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(refine_image_poses, m)?)?;
    Ok(())
}
