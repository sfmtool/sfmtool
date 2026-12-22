// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the adjustment step of a growth loop
//! (``sfmtool._sfmtool.geometry.bundle_adjust_point_subset``; see
//! ``specs/core/geometry/point-subset-adjustment.md``).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::geometry::bundle_adjust::{
    AdjustmentPassesOptions, BaSchedule, CameraRelease, FreePointPolicy,
};
use sfmtool_core::geometry::reconstruction_growth::{
    bundle_adjust_point_subset as core_bundle_adjust_point_subset, PointSubsetAdjustment,
    PointSubsetAdjustmentError, PointSubsetAdjustmentOptions, PointSubsetPasses,
};

use crate::geometry::bundle_adjust::free_point_decision_to_py;
use crate::geometry::bundle_adjust_in_passes::{
    consensus_start_to_py, pass_to_py, passes_end_name, passes_options_from_py,
};
use crate::geometry::bundle_adjust_inclusion::indexes_to_py;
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

/// The adjustment's settings as both bindings take them: the releases, the
/// crossing, and either a schedule with its own settings or the passes'.
pub(crate) struct AdjustmentArgs {
    release: CameraRelease,
    free_points: FreePointPolicy,
    schedule: Option<Vec<BaSchedule>>,
    passes: AdjustmentPassesOptions,
    guard_spared: Option<Vec<bool>>,
    max_iters: usize,
    min_track: usize,
    min_obs: usize,
    inlier_px: f64,
}

impl AdjustmentArgs {
    /// The settings from the bindings' keyword arguments. `passes` and
    /// `guard_spared`, which only the passes read, are refused with
    /// `schedule`, and `min_track` and `inlier_px`, which only a schedule
    /// reads, without one; `max_iters` and `min_obs`
    /// go to whichever runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_py(
        opt_f: bool,
        opt_distortion: bool,
        opt_pp: bool,
        free_points_cross: bool,
        schedule: Option<Vec<(f64, f64)>>,
        passes: Option<&Bound<'_, PyDict>>,
        guard_spared: Option<Vec<bool>>,
        max_iters: usize,
        min_track: Option<usize>,
        min_obs: usize,
        inlier_px: Option<f64>,
    ) -> PyResult<Self> {
        if schedule.is_some() && passes.is_some() {
            return Err(PyValueError::new_err(
                "passes are the settings of the adjustment in passes, which a schedule \
                 replaces; give one or the other",
            ));
        }
        if schedule.is_some() && guard_spared.is_some() {
            return Err(PyValueError::new_err(
                "guard_spared marks what the passes' guard spares, and a schedule has no \
                 guard; give one or the other",
            ));
        }
        if schedule.is_none() && min_track.is_some() {
            return Err(PyValueError::new_err(
                "min_track is the schedule's; the passes' track test takes \
                 passes={'tracks': {'min_track': n}}",
            ));
        }
        if schedule.is_none() && inlier_px.is_some() {
            return Err(PyValueError::new_err(
                "inlier_px is the schedule's; the passes count inliers within their inlier \
                 test, passes={'classes': {'inlier_sigmas': k}} noise levels",
            ));
        }
        let defaults = PointSubsetAdjustmentOptions::default();
        Ok(Self {
            release: CameraRelease {
                focal: opt_f,
                distortion: opt_distortion,
                principal_point: opt_pp,
                ..CameraRelease::HELD
            },
            free_points: FreePointPolicy {
                cross: free_points_cross,
            },
            schedule: schedule.map(|rounds| {
                rounds
                    .into_iter()
                    .map(|(trim_px, loss_scale)| BaSchedule {
                        trim_px,
                        loss_scale,
                    })
                    .collect()
            }),
            passes: passes_options_from_py(passes, max_iters, min_obs)?,
            guard_spared,
            max_iters,
            min_track: min_track.unwrap_or(defaults.min_track),
            min_obs,
            inlier_px: inlier_px.unwrap_or(defaults.inlier_px),
        })
    }

    /// The core options these settings are.
    pub(crate) fn options(&self) -> PointSubsetAdjustmentOptions<'_> {
        PointSubsetAdjustmentOptions {
            release: self.release,
            free_points: self.free_points,
            schedule: self.schedule.as_deref(),
            passes: self.passes.clone(),
            guard_spared: self.guard_spared.as_deref(),
            max_iters: self.max_iters,
            min_track: self.min_track,
            min_obs: self.min_obs,
            inlier_px: self.inlier_px,
        }
    }
}

/// Choose a bundle adjustment's observations as a point subset, adjust the
/// poses, the points and the released camera parameters over them, and count
/// the inliers (see ``specs/core/geometry/point-subset-adjustment.md``).
///
/// The adjustment is given the point subset
/// (``sfmtool.reconstruction.select_point_subset_of_tracks``) of the
/// candidate observations whose point is placed: a ``points`` row whose first
/// coordinate is finite. By default the adjustment in passes
/// (``bundle_adjust_in_passes``) refines the poses of the images and the rows
/// of the points those observations name, deciding between its solves which
/// observations and points to set aside. Every other pose comes back as it
/// was. Every other point row comes back unplaced (NaN), for
/// ``triangulate_unplaced_points`` to fill, and so does every point still set
/// aside when the passes end. Under a ``schedule`` the staged kernel adjusts
/// instead, and every other point row comes back unplaced once a second round
/// has run, and as it went in after a one-round schedule or a first round
/// that exits degenerate.
///
/// The inlier fraction is the inlier count over ``inlier_denominator``: how
/// many observations the same selection keeps with every candidate's point
/// counted as placed and ``min_track_length=1``. That count reads no point
/// and no pose. Under the passes an inlier is an adjusted observation still in
/// the solve when they end whose residual norm is within their inlier test,
/// ``inlier_sigmas`` (5 by default) times the noise level ``sigma_px`` the
/// adjusted state measures; under a ``schedule`` it is an adjusted
/// observation whose residual norm is below ``inlier_px``. ``inlier_bound_px``
/// is the bound. Fractions counted under one bound compare between
/// adjustments at different focals, or from different triangulations, of the
/// same observations.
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
///     schedule: ``None``, the default, for the adjustment in passes, or
///         [(trim_px, loss_scale), ...] staged rounds for the kernel under
///         that schedule.
///     passes: The passes' settings, a dict of
///         ``bundle_adjust_in_passes``' keyword arguments other than
///         ``max_iters`` and ``min_obs`` (``loss_scale_sigmas``,
///         ``guard_sigmas``, ``noise``, ``classes``, ``resection``,
///         ``mismatch``, ``tracks``, ``max_passes``, ``settled_fraction`` and
///         ``settled_sigma_fall``), each at its default where it is missing.
///         Refused with a ``schedule``.
///     guard_spared: Optional (n_obs,) bool, the observations each solve's
///         guard spares, as ``bundle_adjust_in_passes`` takes it. Refused
///         with a ``schedule``, which has no guard.
///     max_iters: LM iteration budget per solve of the passes, or per round
///         of the schedule (default 60).
///     min_track: Trim survivors a point needs to stay in a round of the
///         schedule (default 2); refused without one, where the passes' track
///         test takes ``passes={"tracks": {"min_track": n}}``.
///     min_obs: Below this many observations a solve, or a round of the
///         schedule, exits degenerate: the state passes through and every
///         residual norm is +inf (default 12).
///     inlier_px: The inlier bound in pixels under a schedule; a residual
///         norm equal to it is not an inlier (default 3.0). Refused without
///         a schedule.
///     progress: A ``sfmtool.progress.Progress`` that receives the phases
///         ``Select reference observations``, ``Select observations`` and
///         ``Adjust poses and points``, with the selection's and the
///         adjustment's own phases under them. Cancelling it stops the call.
///         The GIL is released while it runs, and Ctrl+C is answered within
///         about 50 ms.
///
/// Returns:
///     A dict ``{"camera", "quaternions_wxyz" (n_img, 4), "translations"
///     (n_img, 3), "points" (n_points, 3), "point_at_infinity" (n_points,)
///     bool, "observation_in_adjustment" (n_obs,) bool, "residual_norms"
///     (n_obs,), "inlier_bound_px", "inlier_count", "inlier_denominator",
///     "inlier_fraction", "free_point_decision", "passes"}``. The arrays are
///     new; no argument is changed. ``camera`` is the input camera with its
///     released parameters replaced by the solved ones.
///     ``point_at_infinity`` is True where the returned row is a unit
///     direction. ``residual_norms`` holds +inf for an observation the
///     adjustment was not given, and for one whose point is unplaced, behind
///     the camera or outside the camera model's domain. ``inlier_bound_px``
///     is ``None`` where the passes measured no noise level.
///     ``free_point_decision`` is as ``bundle_adjust`` returns it, the last
///     solve's. ``passes`` is ``None`` under a ``schedule``, and otherwise a
///     dict of ``sigma_px`` (the noise level at the adjusted state, or
///     ``None``), ``end`` (``"settled"``, ``"pass_limit"`` or
///     ``"degenerate"``), ``consensus_start`` (as
///     ``bundle_adjust_in_passes`` reports it, its ``set_aside`` in this
///     call's rows, or ``None``), ``passes`` (one dict per pass, as
///     ``bundle_adjust_in_passes`` reports it, its observations in this
///     call's rows), ``set_aside`` (the rows still set aside as mismatches),
///     ``points_set_aside`` (the points still set aside, which come back
///     unplaced), ``stuck`` and ``unconstrained`` (image indexes; an image
///     the adjustment was given no observation of is unconstrained), each
///     ``int64``.
///
/// Raises:
///     ValueError: When an array has the wrong shape or length, a candidate's
///         index is not below its count, the candidates' ``point_indexes``
///         decrease, the selection's arguments are ones
///         ``select_point_subset_of_tracks`` refuses, a setting of the passes
///         is out of its range or not one of theirs, ``passes`` or
///         ``guard_spared`` comes with a ``schedule`` or ``min_track`` or
///         ``inlier_px`` without one,
///         ``schedule`` is empty or holds a trim or loss scale that is not
///         usable, ``inlier_px`` is not positive, a release is one the
///         camera's model cannot take, or the camera carries a rolling
///         shutter the projection cannot apply.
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
    min_observations_per_image = None,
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
    passes = None,
    guard_spared = None,
    max_iters = 60,
    min_track = None,
    min_obs = 12,
    inlier_px = None,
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
    min_observations_per_image: Option<usize>,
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
    passes: Option<Bound<'py, PyDict>>,
    guard_spared: Option<PyReadonlyArray1<'py, bool>>,
    max_iters: usize,
    min_track: Option<usize>,
    min_obs: usize,
    inlier_px: Option<f64>,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let args = AdjustmentArgs::from_py(
        opt_f,
        opt_distortion,
        opt_pp,
        free_points_cross,
        schedule,
        passes.as_ref(),
        guard_spared
            .as_ref()
            .map(|mask| to_contiguous!(mask).into_owned()),
        max_iters,
        min_track,
        min_obs,
        inlier_px,
    )?;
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
    let cam = camera.inner.clone();

    let (out, quats, trans, pts) =
        // The passes resect stuck images on the rayon pool, whose workers run
        // no signal handler, so the calling thread watches for Ctrl+C.
        run(py, progress.as_deref(), Watch::Polled, move |progress| {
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
                &args.options(),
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
    d.set_item("inlier_bound_px", out.inlier_bound_px)?;
    d.set_item("inlier_count", out.inlier_count)?;
    d.set_item("inlier_denominator", out.inlier_denominator)?;
    d.set_item("inlier_fraction", out.inlier_fraction)?;
    d.set_item(
        "free_point_decision",
        free_point_decision_to_py(py, out.free_point_decision.as_ref())?,
    )?;
    d.set_item("passes", passes_to_py(py, out.passes.as_ref())?)?;
    Ok(d)
}

/// What the passes did, as the dict the result carries, or ``None`` under a
/// schedule.
fn passes_to_py<'py>(
    py: Python<'py>,
    passes: Option<&PointSubsetPasses>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(passes) = passes else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("sigma_px", passes.sigma_px)?;
    d.set_item("end", passes_end_name(passes.end))?;
    d.set_item(
        "consensus_start",
        passes
            .consensus_start
            .as_ref()
            .map(|c| consensus_start_to_py(py, c))
            .transpose()?,
    )?;
    let list = PyList::empty(py);
    for pass in &passes.passes {
        list.append(pass_to_py(py, pass)?)?;
    }
    d.set_item("passes", list)?;
    d.set_item("set_aside", indexes_to_py(py, &passes.set_aside))?;
    d.set_item(
        "points_set_aside",
        indexes_to_py(py, &passes.points_set_aside),
    )?;
    d.set_item("stuck", indexes_to_py(py, &passes.stuck))?;
    d.set_item("unconstrained", indexes_to_py(py, &passes.unconstrained))?;
    Ok(d.into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust_point_subset, m)?)?;
    Ok(())
}
