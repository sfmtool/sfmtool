// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the resection of stuck images, `resect_stuck_images`, and the
//! adjustment in passes, `bundle_adjust_in_passes`
//! (`specs/core/geometry/bundle-adjustment.md` § "The resection of stuck
//! images" and § "The passes").

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::geometry::{
    bundle_adjust_in_passes as core_bundle_adjust_in_passes,
    resect_stuck_images as core_resect_stuck_images, AdjustmentPassesOptions, ConsensusStart,
    FreePointPolicy, ImageClassOptions, Inclusion, MedianNoiseOptions, MismatchOptions, PassReport,
    PassesEnd, ResectPoseOptions, SetAsidePoseReport, SplineTrendOptions, StuckResection,
    StuckResectionEnd, StuckResectionOptions, TrackOptions, DEFAULT_PROTECTED_LOSS_SCALE,
};
use sfmtool_core::progress::Cancelled;

use crate::geometry::bundle_adjust::{
    image_prior_from_py, read_cameras, read_mask, read_points, read_scene, round_end_name,
    spline_trend, Releases, SceneArgs,
};
use crate::geometry::bundle_adjust_inclusion::{
    indexes_to_py, solve_to_py, PyInclusion, PyMedianNoise,
};
use crate::geometry::reconstruction_growth::rows_to_py;
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{cancelled_err, run, PyProgress, Watch};

/// The name a stuck image's resection ended under.
fn resection_end_name(end: StuckResectionEnd) -> &'static str {
    match end {
        StuckResectionEnd::Kept => "kept",
        StuckResectionEnd::NotBetter => "not_better",
        StuckResectionEnd::StillStuck => "still_stuck",
        StuckResectionEnd::NoConsensus => "no_consensus",
        StuckResectionEnd::TooFewCorrespondences => "too_few_correspondences",
        StuckResectionEnd::NoCaptureSigma => "no_capture_sigma",
        StuckResectionEnd::Cancelled => "cancelled",
    }
}

/// The name the passes ended under.
pub(crate) fn passes_end_name(end: PassesEnd) -> &'static str {
    match end {
        PassesEnd::Settled => "settled",
        PassesEnd::PassLimit => "pass_limit",
        PassesEnd::Stopped => "stopped",
        PassesEnd::Degenerate => "degenerate",
    }
}

/// One stuck image's resection as a dict of `StuckResection`'s fields, with
/// its two shares.
fn resection_to_py<'py>(py: Python<'py>, r: &StuckResection) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("image", r.image)?;
    d.set_item("end", resection_end_name(r.end))?;
    d.set_item("correspondences", r.correspondences)?;
    d.set_item("observations", r.observations)?;
    d.set_item("inliers_before", r.inliers_before)?;
    d.set_item("inliers_after", r.inliers_after)?;
    d.set_item("share_before", r.share_before())?;
    d.set_item("share_after", r.share_after())?;
    Ok(d)
}

fn resections_to_py<'py>(
    py: Python<'py>,
    resected: &[StuckResection],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for r in resected {
        list.append(resection_to_py(py, r)?)?;
    }
    Ok(list)
}

/// One pass's report as a dict of `PassReport`'s fields.
pub(crate) fn pass_to_py<'py>(py: Python<'py>, p: &PassReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("resected", resections_to_py(py, &p.resected)?)?;
    d.set_item(
        "not_resected_again",
        indexes_to_py(py, &p.not_resected_again),
    )?;
    d.set_item("retriangulated", indexes_to_py(py, &p.retriangulated))?;
    d.set_item("solve_sigma_px", p.solve_sigma_px)?;
    d.set_item("loss_scale_sigmas", p.loss_scale_sigmas)?;
    d.set_item("observations", p.observations)?;
    d.set_item("solved_over", p.solved_over)?;
    d.set_item("start_cost", p.start_cost)?;
    d.set_item("cost", p.cost)?;
    d.set_item("round_end", p.round_end.map(round_end_name))?;
    d.set_item("largest_rotation_deg", p.largest_rotation_deg)?;
    d.set_item("sigma_px", p.sigma_px)?;
    d.set_item("classes_changed", indexes_to_py(py, &p.classes_changed))?;
    d.set_item("stuck", indexes_to_py(py, &p.stuck))?;
    d.set_item("unconstrained", indexes_to_py(py, &p.unconstrained))?;
    d.set_item("set_aside", indexes_to_py(py, &p.set_aside))?;
    d.set_item("readmitted", indexes_to_py(py, &p.readmitted))?;
    d.set_item("points_set_aside", indexes_to_py(py, &p.points_set_aside))?;
    d.set_item("points_readmitted", indexes_to_py(py, &p.points_readmitted))?;
    d.set_item("changed_fraction", p.changed_fraction)?;
    Ok(d)
}

/// The consensus start's report as a dict of `ConsensusStart`'s fields.
pub(crate) fn consensus_start_to_py<'py>(
    py: Python<'py>,
    c: &ConsensusStart,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("start_sigma_px", c.start_sigma_px)?;
    d.set_item("bounds_px", c.bounds_px.clone())?;
    d.set_item("sigma_px", c.sigma_px)?;
    d.set_item("placed", indexes_to_py(py, &c.placed))?;
    d.set_item("set_aside", indexes_to_py(py, &c.set_aside))?;
    d.set_item("points_set_aside", indexes_to_py(py, &c.points_set_aside))?;
    Ok(d)
}

/// The poses the set-aside observations of each image agree on, as a list
/// with one dict of `SetAsidePoseReport`'s fields per image, its pose as
/// ``quaternion_wxyz`` and ``translation`` (each ``None`` where there is no
/// pose).
pub(crate) fn set_aside_poses_to_py<'py>(
    py: Python<'py>,
    poses: &[SetAsidePoseReport],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for r in poses {
        let d = PyDict::new(py);
        d.set_item("image", r.image)?;
        d.set_item("set_aside", r.set_aside)?;
        d.set_item("correspondences", r.correspondences)?;
        d.set_item("included", r.included)?;
        d.set_item("quaternion_wxyz", r.pose.map(|(q, _)| [q.w, q.i, q.j, q.k]))?;
        d.set_item("translation", r.pose.map(|(_, t)| [t.x, t.y, t.z]))?;
        d.set_item("agreeing", r.agreeing)?;
        d.set_item("included_agreeing", r.included_agreeing)?;
        d.set_item("rotation_deg", r.rotation_deg)?;
        d.set_item("centre_shift_depths", r.centre_shift_depths)?;
        d.set_item("other_pose", r.other_pose)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Read one of the passes' option dicts: each key a setting of the step, set
/// by `set`, any other key refused with the keys `keys` names.
fn read_options(
    what: &str,
    dict: Option<&Bound<'_, PyDict>>,
    keys: &str,
    mut set: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool>,
) -> PyResult<()> {
    let Some(dict) = dict else {
        return Ok(());
    };
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        let known = set(&key, &value).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("{what}['{key}']: {e}"))
        })?;
        if !known {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{what} has no key '{key}'; its keys are {keys}"
            )));
        }
    }
    Ok(())
}

fn noise_options(dict: Option<&Bound<'_, PyDict>>) -> PyResult<MedianNoiseOptions> {
    let mut o = MedianNoiseOptions::default();
    read_options("noise", dict, "'min_image_observations'", |k, v| {
        match k {
            "min_image_observations" => o.min_image_observations = v.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(o)
}

fn class_options(dict: Option<&Bound<'_, PyDict>>) -> PyResult<ImageClassOptions> {
    let mut o = ImageClassOptions::default();
    read_options(
        "classes",
        dict,
        "'inlier_sigmas', 'stuck_fraction', 'leave_stuck_fraction' and 'min_observations'",
        |k, v| {
            match k {
                "inlier_sigmas" => o.inlier_sigmas = v.extract()?,
                "stuck_fraction" => o.stuck_fraction = v.extract()?,
                "leave_stuck_fraction" => o.leave_stuck_fraction = v.extract()?,
                "min_observations" => o.min_observations = v.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        },
    )?;
    Ok(o)
}

fn resection_options(dict: Option<&Bound<'_, PyDict>>) -> PyResult<StuckResectionOptions> {
    let mut o = StuckResectionOptions::default();
    read_options(
        "resection",
        dict,
        "'min_consensus', 'seed', 'refine_on_consensus', 'inlier_sigmas' and \
         'keep_fraction'",
        |k, v| {
            match k {
                "min_consensus" => o.resect.min_consensus = v.extract()?,
                "seed" => o.resect.seed = v.extract()?,
                "refine_on_consensus" => o.resect.refine_on_consensus = v.extract()?,
                "inlier_sigmas" => o.inlier_sigmas = v.extract()?,
                "keep_fraction" => o.keep_fraction = v.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        },
    )?;
    Ok(o)
}

fn mismatch_options(dict: Option<&Bound<'_, PyDict>>) -> PyResult<MismatchOptions> {
    let mut o = MismatchOptions::default();
    read_options(
        "mismatch",
        dict,
        "'set_aside_sigmas' and 'readmit_sigmas'",
        |k, v| {
            match k {
                "set_aside_sigmas" => o.set_aside_sigmas = v.extract()?,
                "readmit_sigmas" => o.readmit_sigmas = v.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        },
    )?;
    Ok(o)
}

fn track_options(dict: Option<&Bound<'_, PyDict>>) -> PyResult<TrackOptions> {
    let mut o = TrackOptions::default();
    read_options(
        "tracks",
        dict,
        "'min_track', 'inlier_sigmas' and 'readmit_sigmas'",
        |k, v| {
            match k {
                "min_track" => o.min_track = v.extract()?,
                "inlier_sigmas" => o.inlier_sigmas = v.extract()?,
                "readmit_sigmas" => o.readmit_sigmas = v.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        },
    )?;
    Ok(o)
}

/// The passes' settings from a dict of `bundle_adjust_in_passes`' keyword
/// arguments other than `max_iters` and `min_obs`, which the caller gives: a
/// missing key at its default, an unknown key or a value of the wrong type a
/// `ValueError`. `EditedReconstruction.bundle_adjust` reads its `passes`
/// argument with it.
pub(crate) fn passes_options_from_py(
    dict: Option<&Bound<'_, PyDict>>,
    max_iters: usize,
    min_obs: usize,
) -> PyResult<AdjustmentPassesOptions> {
    let mut o = AdjustmentPassesOptions {
        max_iters,
        min_obs,
        ..AdjustmentPassesOptions::default()
    };
    read_options(
        "passes",
        dict,
        "'loss_scale_sigmas', 'guard_sigmas', 'noise', 'classes', 'resection', \
         'mismatch', 'set_aside_floor_fraction', 'tracks', 'max_passes', 'settled_fraction', \
         'settled_sigma_fall', 'consensus_start' and 'set_aside_poses'",
        |k, v| {
            let step = || -> PyResult<Option<Bound<'_, PyDict>>> {
                if v.is_none() {
                    Ok(None)
                } else {
                    Ok(Some(v.cast::<PyDict>()?.clone()))
                }
            };
            match k {
                "loss_scale_sigmas" => o.loss_scale_sigmas = v.extract()?,
                "guard_sigmas" => o.guard_sigmas = v.extract()?,
                "noise" => o.noise = noise_options(step()?.as_ref())?,
                "classes" => o.classes = class_options(step()?.as_ref())?,
                "resection" => o.resection = resection_options(step()?.as_ref())?,
                "mismatch" => o.mismatch = mismatch_options(step()?.as_ref())?,
                "set_aside_floor_fraction" => o.set_aside_floor_fraction = v.extract()?,
                "tracks" => o.tracks = track_options(step()?.as_ref())?,
                "max_passes" => o.max_passes = v.extract()?,
                "settled_fraction" => o.settled_fraction = v.extract()?,
                "settled_sigma_fall" => o.settled_sigma_fall = v.extract()?,
                "consensus_start" => o.consensus_start = v.extract()?,
                "set_aside_poses" => o.set_aside_poses = v.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        },
    )?;
    Ok(o)
}

/// Resect each image ``inclusion`` classes stuck from scratch, and keep the
/// new pose where it fits more of the image's observations, and enough of
/// them that the image would no longer be stuck
/// (``specs/core/geometry/bundle-adjustment.md`` § "The resection of stuck
/// images").
///
/// Each stuck image is resected by RANSAC with no initial pose against the
/// current points, which do not move, from its observations that the caller
/// has not excluded whose point is included, and its new pose is kept only
/// where strictly more of those observations are within ``inlier_sigmas``
/// times the capture's σ (``noise.sigma_px``) at it than at the old pose, and
/// at least ``keep_fraction`` of them.
///
/// Args:
///     cameras, image_camera, quaternions_wxyz, translations, points, uv,
///         obs_image, obs_point: As ``bundle_adjust_solve``.
///     inclusion: The ``Inclusion`` whose stuck images are resected, as
///         ``classify_images`` wrote it; not changed.
///     noise: The ``MedianNoise`` the keep test reads the capture's σ of.
///     point_at_infinity, image_adjustments,
///         image_radial_bspline_adjustments, image_rolling_shutter_rates,
///         rolling_shutter_scanlines: As ``bundle_adjust_solve``. Each image is
///         read through its camera with its own adjustment applied.
///     min_consensus: The RANSAC's consensus floor; an image with fewer
///         correspondences, or fewer than 6, is not attempted (default 12).
///     seed: The base seed; each image's RANSAC is seeded from it and the
///         image's index (default 0).
///     refine_on_consensus: Refine the RANSAC pose on its consensus alone
///         (default True).
///     inlier_sigmas: The keep test in units of the capture's σ (default 5).
///     keep_fraction: The share of the image's observations a new pose must
///         have within the keep test to be kept (default 0.6; in [0, 1]).
///     progress: A ``sfmtool.progress.Progress`` that receives the phase
///         ``Resect stuck images`` with a count of the images done.
///         Cancelling it stops the call. The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"quaternions_wxyz" (n_img, 4), "translations" (n_img, 3),
///     "resected"}``: the poses, each kept image's new and every other as
///     given, and one dict per stuck image, in image order, of ``image``,
///     ``end`` (``"kept"``, ``"not_better"``, ``"still_stuck"``,
///     ``"no_consensus"``, ``"too_few_correspondences"`` or
///     ``"no_capture_sigma"``),
///     ``correspondences``, ``observations``, ``inliers_before`` and
///     ``inliers_after`` (each ``None`` where nothing was judged), and
///     ``share_before`` and ``share_after`` (NaN where the count is ``None``
///     or there is no observation). No argument is changed.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, cameras ``bundle_adjust_solve`` would refuse, a
///         noise level that is not positive and finite, an ``inlier_sigmas``
///         that is not positive, and a ``keep_fraction`` outside [0, 1].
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
    inclusion,
    noise,
    *,
    point_at_infinity = None,
    image_adjustments = None,
    image_radial_bspline_adjustments = None,
    image_rolling_shutter_rates = None,
    rolling_shutter_scanlines = None,
    min_consensus = ResectPoseOptions::default().min_consensus,
    seed = ResectPoseOptions::default().seed,
    refine_on_consensus = ResectPoseOptions::default().refine_on_consensus,
    inlier_sigmas = StuckResectionOptions::default().inlier_sigmas,
    keep_fraction = StuckResectionOptions::default().keep_fraction,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn resect_stuck_images<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    inclusion: PyRef<'py, PyInclusion>,
    noise: PyRef<'py, PyMedianNoise>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    min_consensus: usize,
    seed: u64,
    refine_on_consensus: bool,
    inlier_sigmas: f64,
    keep_fraction: f64,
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
    let options = StuckResectionOptions {
        resect: ResectPoseOptions {
            min_consensus,
            seed,
            refine_on_consensus,
        },
        inlier_sigmas,
        keep_fraction,
    };
    let inclusion = &inclusion.inner;
    let noise = &noise.inner;

    let (out, cancelled) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let out = core_resect_stuck_images(
            &cams.ba_cameras(None),
            &mut quats,
            &mut trans,
            &pts,
            at_infinity.as_deref(),
            &uv_rows,
            &oi,
            &op,
            inclusion,
            noise,
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let resected = out.map_err(value_err)?;
    if cancelled {
        return Err(cancelled_err(Cancelled));
    }
    let q_rows: Vec<[f64; 4]> = quats
        .iter()
        .map(|q| {
            let q = q.into_inner();
            [q.w, q.i, q.j, q.k]
        })
        .collect();
    let t_rows: Vec<[f64; 3]> = trans.iter().map(|t| [t.x, t.y, t.z]).collect();
    let d = PyDict::new(py);
    d.set_item("quaternions_wxyz", rows_to_py(py, &q_rows)?)?;
    d.set_item("translations", rows_to_py(py, &t_rows)?)?;
    d.set_item("resected", resections_to_py(py, &resected)?)?;
    Ok(d)
}

/// A bundle adjustment in passes: the plain solve, and between solves the
/// decision steps, until the decisions settle
/// (``specs/core/geometry/bundle-adjustment.md`` § "The passes").
///
/// Each pass measures σ at the residuals the state has, resects the images
/// the inclusion classes stuck (but not again one whose kept pose the next
/// solve left stuck), re-triangulates the points set aside as
/// inconsistent, solves over the observations the inclusion gives at a loss
/// scale of ``loss_scale_sigmas[k]`` σ and a guard of ``guard_sigmas`` σ,
/// then measures σ at the solve's residuals, classifies the images and tests
/// the mismatches and the tracks. An observation or a point the caller marks
/// ``excluded`` in ``inclusion`` is never tested, read or re-admitted.
///
/// Args:
///     cameras, image_camera, quaternions_wxyz, translations, points, uv,
///         obs_image, obs_point: As ``bundle_adjust_solve``.
///     inclusion: The start, an ``Inclusion``; ``None`` (the default) is
///         ``Inclusion.everything``. Not changed.
///     point_at_infinity, held, distance, distance_from, free_points_cross,
///         protected, protected_loss_scale, opt_f, opt_k1, opt_bspline,
///         opt_pp, opt_image_f, opt_image_pp, opt_image_radial_bspline,
///         opt_image_rolling_shutter, image_adjustments,
///         image_radial_bspline_adjustments, image_rolling_shutter_rates,
///         rolling_shutter_scanlines, image_prior, bspline_trend,
///         bspline_trend_cubic: As ``bundle_adjust_solve``, passed to every solve.
///     guard_spared: Optional (n_obs,) bool, the observations every solve's
///         guard spares, as ``bundle_adjust_solve`` takes it. No decision
///         step reads it: a spared observation is tested, set aside and
///         re-admitted as any other.
///     loss_scale_sigmas: Each pass's loss scale in units of σ; the last
///         entry repeats (default [40, 16, 8]).
///     guard_sigmas: Each solve's guard in units of σ (default 20; +inf is
///         no guard).
///     max_iters: Each solve's LM iteration budget (default 60).
///     min_obs: Each solve's degenerate exit (default 12).
///     noise: Optional dict of ``median_noise``'s setting,
///         ``min_image_observations``.
///     classes: Optional dict of ``classify_images``'s settings,
///         ``inlier_sigmas``, ``stuck_fraction``, ``leave_stuck_fraction``
///         and ``min_observations``.
///     resection: Optional dict of ``resect_stuck_images``'s settings,
///         ``min_consensus``, ``seed``, ``refine_on_consensus``,
///         ``inlier_sigmas`` and ``keep_fraction``.
///     mismatch: Optional dict of ``decide_mismatches``'s settings,
///         ``set_aside_sigmas`` and ``readmit_sigmas``.
///     tracks: Optional dict of ``decide_tracks``'s settings, ``min_track``,
///         ``inlier_sigmas`` and ``readmit_sigmas``.
///     set_aside_floor_fraction: The least the mismatch test's and the track
///         test's bounds may be in an image, as a share of the larger
///         dimension of its camera: neither test sets aside an observation
///         under that many pixels however small σ is. The consensus start
///         does not read it (default 0, no floor; in [0, 1]).
///     max_passes: The most passes that run (default 8).
///     settled_fraction: A pass that changes no more than this share of the
///         observations in the data, resects no image and classes none newly
///         stuck settles the passes (default 0.003), if it read the last
///         entry of ``loss_scale_sigmas`` and σ fell by no more than
///         ``settled_sigma_fall`` in it.
///     settled_sigma_fall: A pass over whose solve σ fell by more than this
///         share of the σ the solve was read in does not settle the passes
///         (default 0.1; in [0, 1]).
///     consensus_start: Whether the passes begin by placing every free point
///         in the solve again by the consensus fit at a bound of the
///         mismatch test's ``set_aside_sigmas`` times σ, or times the σ
///         the residuals' lower quartile reads where that is lower, setting
///         aside the observations it names as disagreeing and the points it
///         finds no consensus for, where that lowers σ (default True).
///     set_aside_poses: Whether the passes end by fitting a pose to each
///         fitting image's set-aside observations and reporting it in
///         ``set_aside_poses`` (default True). It moves nothing.
///     progress: A ``sfmtool.progress.Progress`` that receives a ``pass``
///         phase per pass, with the resection, re-triangulation, solve and
///         decision phases inside it. Cancelling it stops the call. The GIL
///         is released while it runs.
///
/// Returns:
///     A dict ``{"solve", "consensus_start", "inclusion", "passes", "end",
///     "set_aside_poses"}``.
///     ``solve`` is the last pass's solve as ``bundle_adjust_solve``
///     returns it, whose poses, points, cameras and image adjustments are the
///     state the passes ended at, or ``None`` where no solve ran, as when the
///     start has no residual to measure σ over, and the state is the input's.
///     ``consensus_start`` is ``None`` where the consensus start did not
///     run, and otherwise a dict: ``start_sigma_px``, ``bounds_px`` (each
///     round's bound, px), ``sigma_px`` (``None`` where no round lowered σ
///     and nothing changed), and ``placed``, ``set_aside`` and
///     ``points_set_aside`` (int64 indexes).
///     ``inclusion`` is the ``Inclusion`` as the last pass left it.
///     ``passes`` holds one dict per pass: ``resected`` (as
///     ``resect_stuck_images`` reports it), ``not_resected_again`` (the
///     images stuck when the pass began that it did not resect, since a pose
///     an earlier pass kept left them stuck), ``retriangulated``,
///     ``solve_sigma_px``, ``loss_scale_sigmas``, ``observations``,
///     ``solved_over``, ``start_cost`` and ``cost`` (or ``None``),
///     ``round_end`` (or ``None``), ``largest_rotation_deg``, ``sigma_px``
///     (or ``None``), ``classes_changed``, ``stuck``, ``unconstrained``,
///     ``set_aside``, ``readmitted``, ``points_set_aside``,
///     ``points_readmitted`` (each int64 indexes) and ``changed_fraction``.
///     ``end`` is ``"settled"``, ``"pass_limit"`` or ``"degenerate"``.
///     ``set_aside_poses`` holds one dict per image classed fitting when the
///     passes ended with an observation set aside as a mismatch, in image
///     order: ``image``, ``set_aside``, ``correspondences`` (those of finite
///     points the RANSAC reads) and ``included`` (counts of the image's
///     observations of included points), ``quaternion_wxyz`` and
///     ``translation`` (the RANSAC pose from the set-aside observations,
///     world to camera, or ``None`` where there are fewer correspondences
///     than the resection's floor or no consensus), ``agreeing`` and
///     ``included_agreeing`` (the set-aside and the included observations
///     within the image classes' ``inlier_sigmas`` times σ at that pose),
///     ``rotation_deg``, ``centre_shift_depths`` (the centre's move over the
///     median distance to the image's points) and ``other_pose`` (whether
///     the set-aside observations agree on that pose and the included ones
///     do not); empty with ``set_aside_poses=False`` or a degenerate end.
///     No argument is changed.
///
/// Raises:
///     ValueError: For what ``bundle_adjust_solve`` refuses, an ``inclusion``
///         not as long as the observations, points and images, an option
///         dict with an unknown key or a value of the wrong type, a step's
///         setting out of its range, an empty ``loss_scale_sigmas``, a
///         ``max_passes`` of 0, and a ``set_aside_floor_fraction``,
///         ``settled_fraction`` or ``settled_sigma_fall`` outside [0, 1].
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
    *,
    inclusion = None,
    point_at_infinity = None,
    held = None,
    distance = None,
    distance_from = None,
    free_points_cross = FreePointPolicy::default().cross,
    protected = None,
    protected_loss_scale = DEFAULT_PROTECTED_LOSS_SCALE,
    guard_spared = None,
    opt_f = false,
    opt_k1 = false,
    opt_bspline = false,
    opt_pp = false,
    opt_image_f = false,
    opt_image_pp = false,
    opt_image_radial_bspline = false,
    opt_image_rolling_shutter = false,
    image_adjustments = None,
    image_radial_bspline_adjustments = None,
    image_rolling_shutter_rates = None,
    rolling_shutter_scanlines = None,
    image_prior = None,
    bspline_trend = Some(SplineTrendOptions::default().support_weight),
    bspline_trend_cubic = SplineTrendOptions::default().cubic,
    loss_scale_sigmas = AdjustmentPassesOptions::default().loss_scale_sigmas,
    guard_sigmas = AdjustmentPassesOptions::default().guard_sigmas,
    max_iters = AdjustmentPassesOptions::default().max_iters,
    min_obs = AdjustmentPassesOptions::default().min_obs,
    noise = None,
    classes = None,
    resection = None,
    mismatch = None,
    tracks = None,
    set_aside_floor_fraction = AdjustmentPassesOptions::default().set_aside_floor_fraction,
    max_passes = AdjustmentPassesOptions::default().max_passes,
    settled_fraction = AdjustmentPassesOptions::default().settled_fraction,
    settled_sigma_fall = AdjustmentPassesOptions::default().settled_sigma_fall,
    consensus_start = AdjustmentPassesOptions::default().consensus_start,
    set_aside_poses = AdjustmentPassesOptions::default().set_aside_poses,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_in_passes<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    inclusion: Option<PyRef<'py, PyInclusion>>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    held: Option<PyReadonlyArray1<'py, bool>>,
    distance: Option<PyReadonlyArray1<'py, f64>>,
    distance_from: Option<Bound<'py, PyAny>>,
    free_points_cross: bool,
    protected: Option<PyReadonlyArray1<'py, bool>>,
    protected_loss_scale: f64,
    guard_spared: Option<PyReadonlyArray1<'py, bool>>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    image_prior: Option<Bound<'py, PyDict>>,
    bspline_trend: Option<f64>,
    bspline_trend_cubic: bool,
    loss_scale_sigmas: Vec<f64>,
    guard_sigmas: f64,
    max_iters: usize,
    min_obs: usize,
    noise: Option<Bound<'py, PyDict>>,
    classes: Option<Bound<'py, PyDict>>,
    resection: Option<Bound<'py, PyDict>>,
    mismatch: Option<Bound<'py, PyDict>>,
    tracks: Option<Bound<'py, PyDict>>,
    set_aside_floor_fraction: f64,
    max_passes: usize,
    settled_fraction: f64,
    settled_sigma_fall: f64,
    consensus_start: bool,
    set_aside_poses: bool,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let SceneArgs {
        mut quats,
        mut trans,
        points: mut pts,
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
    let releases = Releases {
        f: opt_f,
        k1: opt_k1,
        bspline: opt_bspline,
        pp: opt_pp,
        image_f: opt_image_f,
        image_pp: opt_image_pp,
        image_radial_bspline: opt_image_radial_bspline,
        image_rolling_shutter: opt_image_rolling_shutter,
    };
    let cams = read_cameras(
        &cameras,
        &image_camera,
        image_adjustments.as_ref(),
        image_radial_bspline_adjustments.as_ref(),
        image_rolling_shutter_rates.as_ref(),
        rolling_shutter_scanlines.as_deref(),
        quats.len(),
        Some(&releases),
    )?;
    let prior = image_prior_from_py(image_prior.as_ref())?;
    let point_args = read_points(
        pts.len(),
        quats.len(),
        oi.len(),
        point_at_infinity.as_ref(),
        held.as_ref(),
        distance.as_ref(),
        distance_from.as_ref(),
        protected.as_ref(),
        protected_loss_scale,
    )?;
    let guard_spared = read_mask(guard_spared.as_ref(), "guard_spared", "n_obs", oi.len())?;
    let start = match &inclusion {
        Some(inclusion) => inclusion.inner.clone(),
        None => Inclusion::everything(oi.len(), pts.len(), quats.len()),
    };
    let options = AdjustmentPassesOptions {
        loss_scale_sigmas,
        guard_sigmas,
        max_iters,
        min_obs,
        noise: noise_options(noise.as_ref())?,
        classes: class_options(classes.as_ref())?,
        resection: resection_options(resection.as_ref())?,
        mismatch: mismatch_options(mismatch.as_ref())?,
        tracks: track_options(tracks.as_ref())?,
        set_aside_floor_fraction,
        max_passes,
        settled_fraction,
        settled_sigma_fall,
        consensus_start,
        set_aside_poses,
    };
    let trend = spline_trend(bspline_trend, bspline_trend_cubic);

    let (out, cancelled) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let out = core_bundle_adjust_in_passes(
            &cams.ba_cameras(trend),
            &mut quats,
            &mut trans,
            &mut pts,
            &uv_rows,
            &oi,
            &op,
            point_args.point_at_infinity.as_deref(),
            point_args.constraints.as_ref(),
            FreePointPolicy {
                cross: free_points_cross,
            },
            point_args.protected.as_deref(),
            protected_loss_scale,
            guard_spared.as_deref(),
            releases.f,
            releases.k1,
            releases.bspline,
            releases.pp,
            releases.image_f,
            releases.image_pp,
            releases.image_radial_bspline,
            releases.image_rolling_shutter,
            Some(&prior),
            start,
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let out = out.map_err(value_err)?;
    if cancelled || out.end == PassesEnd::Stopped {
        return Err(cancelled_err(Cancelled));
    }
    let d = PyDict::new(py);
    let solve = out
        .solve
        .map(|solve| solve_to_py(py, solve, &quats, &trans, &pts))
        .transpose()?;
    d.set_item("solve", solve)?;
    d.set_item(
        "consensus_start",
        out.consensus_start
            .as_ref()
            .map(|c| consensus_start_to_py(py, c))
            .transpose()?,
    )?;
    d.set_item(
        "inclusion",
        PyInclusion {
            inner: out.inclusion,
        },
    )?;
    let passes = PyList::empty(py);
    for p in &out.passes {
        passes.append(pass_to_py(py, p)?)?;
    }
    d.set_item("passes", passes)?;
    d.set_item("end", passes_end_name(out.end))?;
    d.set_item(
        "set_aside_poses",
        set_aside_poses_to_py(py, &out.set_aside_poses)?,
    )?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(resect_stuck_images, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust_in_passes, m)?)?;
    Ok(())
}
